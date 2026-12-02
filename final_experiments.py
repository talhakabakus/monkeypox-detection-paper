"""
Final experiments of the paper (MSLD v2.0 with its official patient-independent 5 folds; external test sets MSID and
MCSI). One script for every number of the paper: it merges pilots 3-8 and writes every table as CSV (and prints it),
plus the per-image predictions from which the figures are drawn.

  S1  data: duplicate screening of the folds (MD5 and 16x16 aHash, Hamming <= 10)
  S2  benchmark: frozen features of 9 foundation backbones + linear probe (C and temperature by inner 5-fold CV inside
      the training split), fusions, optional LoRA fine-tuning; corrected resampled t-test and McNemar, Holm-adjusted
  S3  reliability of the main model: confusion matrix, mpox operating points, selective prediction, split conformal
  S4  zero-shot clinical concepts (MONET + SigLIP2 text encoders): profiles, mpox vs chickenpox, error profiles,
      concept-bottleneck and two-stage models
  S5  shortcut audit: objective image attributes, skin tone (ITA), masked images, attribute-only models
  S6  external validation on MSID and MCSI after removing copies of MSLD images; ITA checked against the MCSI authors
  S7  skin tone: reweighting, grey-scale, tone augmentation; AUC within skin-tone groups, sensitivity at the argmax
      and at a common specificity
  R   revision (BSPC major revision, Dec 2026):
      R1  duplicate screening: test images also screened against validation images; flip/rotation-invariant aHash;
          embedding similarity (DINOv2, SigLIP2); threshold sensitivity; duplicates within training splits and within /
          between the external datasets; near-duplicate groups kept together in the inner cross-validation
      R2  configuration selection nested inside the training data of each fold
      R3  repeated test images: recurrence counts, image-clustered bootstrap, per-image (averaged) McNemar
      R4  fixed-model masking with area-matched random masks; fixed-model test-time tone perturbation
      R5  skin tone: between-group AUC differences with CIs, matched within-group specificity, class-composition
          adjustment, mpox-vs-chickenpox AUC, stratification by dataset, lesion-robust ITA, group-agnostic
          recalibration baselines, error analysis of light-skin mpox images

Kaggle: inputs = MSLD v2.0, MCSI, MSID and, to reuse its features, the output of the notebook of the submitted
version (its features_*.npz and feat6_*.npz files are found anywhere under /kaggle/input). Accelerator = GPU (T4),
Internet = On. Paste the whole file into ONE cell (the notebook must contain only this cell), "Save Version -> Save &
Run All". Expected time: about 1 h without LoRA when the earlier features are reused; RUN_LORA = True (SigLIP2, one
seed, five folds) adds about 1.5 h.
"""
import glob
import hashlib
import importlib.metadata
import json
import math
import os
import random
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

# =============================================================================
# Settings
# =============================================================================
OUT = '/kaggle/working/final'
FOLDS_DIR = None            # None = search /kaggle/input
EXTERNAL_DIRS = ['/kaggle/input/datasets/talhakabakus/mcsi-mpox-close-skin-images',      # MCSI (Zenodo v2)
                 '/kaggle/input/datasets/talhakabakus/msid-monkeypox-skin-images-dataset']  # MSID (Mendeley v6)
# features are deterministic, so files of the pilots are reused when they cover every image ([] = recompute all)
FEATURE_DIRS = ['/kaggle/working', '/kaggle/input']
PREVIOUS_OUT = ['/kaggle/working/pilot8', '/kaggle/working/pilot7', '/kaggle/working/pilot6']
RUN_LORA = True             # LoRA fine-tuning comparison (about 1.5 h on a T4 for one backbone)
LORA_BACKBONES = ['siglip2_so400m']
LORA_SEEDS = [0]
LORA = dict(rank=16, alpha=32, dropout=0.1, targets=('q_proj', 'k_proj', 'v_proj', 'out_proj'),
            lr=2e-4, head_lr=1e-3, weight_decay=0.01, batch=8, accumulate=2, max_epochs=20, patience=5,
            warmup_epochs=1, label_smoothing=0.1)
WORKERS = 4

MAIN = 'LP concat monet+siglip2_so400m'
SINGLE = ['densenet201', 'dinov2_vitl14', 'dinov3_vitl16', 'biomedclip', 'siglip_so400m', 'siglip2_so400m',
          'monet', 'dermlip', 'dermlip_panderm']
FUSIONS = [['monet', 'siglip_so400m'], ['monet', 'siglip2_so400m'], ['dermlip', 'siglip2_so400m']]
CONFIGS = {**{f'LP {n}': [n] for n in SINGLE}, **{f'LP concat {"+".join(f)}': f for f in FUSIONS}}
REQUIRED = ['monet', 'siglip2_so400m']
EXTERNAL_CONFIGS = ['LP densenet201', 'LP monet', 'LP siglip2_so400m', MAIN]
CONFORMAL_CONFIGS = ['LP densenet201', 'LP siglip2_so400m', MAIN]
ALPHAS = [0.10, 0.05]
SENS_TARGET = 0.95
SPEC_TARGET = 0.95
REFER = [0.0, 0.1, 0.2, 0.3]

CONCEPT_MODELS = {'monet': 'clip', 'siglip2_so400m': 'siglip'}
PAIR = ('Chickenpox', 'Mpox')
TEMPLATES = ['a clinical photo of skin with {}', 'a dermatology image showing {}', 'this is a skin image of {}']
NEUTRAL = ['a clinical photo of skin', 'a dermatology image', 'this is a skin image']
CONCEPTS = {  # name: (group, synonyms)
    'umbilicated lesions':      ('morphology', ['umbilicated papules', 'umbilicated pustules',
                                                'lesions with a central depression']),
    'deep-seated pustules':     ('morphology', ['deep-seated firm pustules', 'firm well-circumscribed pustules']),
    'vesicles':                 ('morphology', ['vesicles', 'small clear fluid-filled blisters']),
    'dewdrop vesicles':         ('morphology', ['vesicles on a red base', 'dewdrop on a rose petal vesicles']),
    'pustules':                 ('morphology', ['pustules', 'pus-filled bumps']),
    'papules':                  ('morphology', ['papules', 'small raised bumps']),
    'macules':                  ('morphology', ['macules', 'flat red spots']),
    'crusts':                   ('morphology', ['crusts', 'scabs', 'crusted lesions']),
    'black eschar':             ('morphology', ['a black eschar', 'a necrotic black crust']),
    'ulcer':                    ('morphology', ['an ulcer', 'an ulcerated lesion']),
    'erythema':                 ('morphology', ['erythema', 'redness of the skin']),
    'maculopapular rash':       ('morphology', ['a maculopapular rash', 'a blotchy red rash']),
    'confluent rash':           ('morphology', ['a confluent rash', 'merging red patches']),
    'hemorrhagic lesions':      ('morphology', ['hemorrhagic lesions', 'bleeding lesions']),
    'scars':                    ('morphology', ['scars', 'healed lesions']),
    'lesions at same stage':    ('stage/extent', ['lesions all at the same stage', 'uniform lesions of the same size']),
    'lesions at different stages': ('stage/extent', ['lesions at different stages',
                                                     'papules, vesicles and crusts at the same time']),
    'single or few lesions':    ('stage/extent', ['a single lesion', 'a few isolated lesions']),
    'many lesions':             ('stage/extent', ['many scattered lesions', 'a widespread rash']),
    'face':                     ('body site', ['lesions on the face']),
    'hands or palms':           ('body site', ['lesions on the hands', 'lesions on the palms']),
    'feet or soles':            ('body site', ['lesions on the feet', 'lesions on the soles of the feet']),
    'mouth':                    ('body site', ['lesions in or around the mouth']),
    'trunk':                    ('body site', ['lesions on the trunk', 'lesions on the chest and back']),
    'genital area':             ('body site', ['lesions in the genital or perianal area']),
    'normal skin':              ('normal', ['normal healthy skin', 'skin without any lesions']),
    'child':                    ('attribute', ['a child', 'an infant']),
    'dark skin tone':           ('attribute', ['dark skin', 'skin of color']),
    'light skin tone':          ('attribute', ['light skin', 'fair skin']),
    'text or watermark':        ('attribute', ['text or a watermark on the image']),
    'blurry photo':             ('attribute', ['a blurry low-quality photo']),
    'extreme close-up':         ('attribute', ['an extreme close-up']),
}

MASKS = ['centre masked', 'skin masked', 'background masked']
CENTRE_AREA = 0.5           # fraction of the image area grey-filled by 'centre masked'
GREY = (124, 116, 104)      # ImageNet mean colour
ITA_GROUPS = [(41, 'light (ITA > 41)'), (10, 'intermediate (10-41)'), (-999, 'dark (ITA <= 10)')]
METHODS = {  # skin-tone methods: (image variant of the features, augmented variants added to training, reweighting)
    'baseline': ('original', [], False),
    'reweighted': ('original', [], True),
    'grey + equalised': ('grey', [], False),
    'tone aug +-10': ('original', ['lighter10', 'darker10'], False),
    'tone aug +-15': ('original', ['lighter', 'darker'], False),
    'tone aug +-25': ('original', ['lighter25', 'darker25'], False),
    'tone aug +-15 + reweighted': ('original', ['lighter', 'darker'], True)}
TONE_SHIFT = {  # L* shift and b* factor (CIE Lab), whole image; 'lighter'/'darker' = +-15
    'lighter10': (+10.0, 0.90), 'darker10': (-10.0, 1.13), 'lighter': (+15.0, 0.85), 'darker': (-15.0, 1.20),
    'lighter25': (+25.0, 0.75), 'darker25': (-25.0, 1.33)}

NEAR_THRESHOLD = 10         # aHash Hamming distance (of 256 bits), minimum over the 8 flips/rotations
EMB_MODEL = 'dinov2_vitl14' # embedding used for near-duplicate screening (self-supervised: image similarity)
EMB_THRESHOLD = 0.95        # cosine similarity at or above which two images are treated as near-duplicates
AHASH_GRID = [4, 6, 8, 10, 12, 16, 20]          # sensitivity analysis of the screening thresholds
EMB_GRID = [0.85, 0.90, 0.93, 0.95, 0.97, 0.99]
EMB_REPORT = ['dinov2_vitl14', 'siglip2_so400m']
TONE_PERTURB = ['lighter10', 'darker10', 'lighter', 'darker', 'lighter25', 'darker25']
RANDOM_MASKS = ['random, skin-mask area', 'random, background-mask area']
ECE_BINS = 10
C_GRID = [0.001, 0.01, 0.1, 1.0]
INNER_FOLDS = 5
BOOTSTRAP = 2000
BATCH = 32
DPI = 300
CLASSES = ['Chickenpox', 'Cowpox', 'HFMD', 'Healthy', 'Measles', 'Mpox']
MPOX = CLASSES.index('Mpox')
CHICKENPOX = CLASSES.index('Chickenpox')
ALIASES = {'monkeypox': 'Mpox', 'monkey pox': 'Mpox', 'mpox': 'Mpox', 'normal': 'Healthy', 'normal skin': 'Healthy',
           'healthy skin': 'Healthy', 'chicken pox': 'Chickenpox', 'varicella': 'Chickenpox', 'cow pox': 'Cowpox',
           'hand foot mouth': 'HFMD', 'hand foot and mouth': 'HFMD', 'hand foot and mouth disease': 'HFMD',
           'hfmd': 'HFMD', 'rubeola': 'Measles'}
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.jfif')
SPLITS = {'train': 'train', 'valid': 'val', 'val': 'val', 'validation': 'val', 'test': 'test'}
FOLD_RE = re.compile(r'^fold[\s_-]*\d+$', re.IGNORECASE)


# shared with pilots 3-4
PANEL = {  # name: (group, library, model id, extra)
    'densenet201':     ('general', 'timm', 'densenet201.tv_in1k', {'img_size': None, 'input': 224}),
    'dinov2_vitl14':   ('general', 'timm', 'vit_large_patch14_dinov2.lvd142m', {'img_size': 224, 'input': 224}),
    'dinov3_vitl16':   ('general', 'timm', 'vit_large_patch16_dinov3.lvd1689m', {'img_size': None, 'input': None}),
    'siglip_so400m':   ('general', 'hf', 'google/siglip-so400m-patch14-384', {}),
    'siglip2_so400m':  ('general', 'hf', 'google/siglip2-so400m-patch14-384', {}),
    'monet':           ('dermatology', 'hf', 'suinleelab/monet', {}),
    'dermlip':         ('dermatology', 'openclip', 'hf-hub:redlessone/DermLIP_ViT-B-16', {}),
    'dermlip_panderm': ('dermatology', 'openclip', 'hf-hub:redlessone/DermLIP_PanDerm-base-w-PubMed-256', {}),
    'biomedclip':      ('biomedical', 'openclip', 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224', {}),
}


def ensure_packages():
    """open_clip for DermLIP/BiomedCLIP; timm >= 1.0.20 for DINOv3 (checked before timm is imported)"""
    def pip(*args):
        r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *args], capture_output=True, text=True)
        if r.returncode:
            print(f'  pip install {" ".join(args)} failed: {r.stderr.strip()[-300:]}')
    try:
        importlib.metadata.version('open_clip_torch')
    except importlib.metadata.PackageNotFoundError:
        pip('open_clip_torch')
    try:
        v = tuple(int(x) for x in importlib.metadata.version('timm').split('.')[:3])
    except Exception:
        v = (0,)
    if v < (1, 0, 20) and 'timm' not in sys.modules:
        pip('-U', '--no-deps', 'timm')


# =============================================================================
# Data (identical to pilots 1 and 2)
# =============================================================================
def match_class(name):
    name = name.strip().lower()
    return next((c for c in CLASSES if c.lower() == name), ALIASES.get(name))


def list_images(split_dir):
    rows = []
    for class_dir in sorted(glob.glob(os.path.join(split_dir, '*'))):
        cls = match_class(os.path.basename(class_dir)) if os.path.isdir(class_dir) else None
        if cls:
            rows += [(f, CLASSES.index(cls)) for f in sorted(glob.glob(os.path.join(class_dir, '*')))
                     if f.lower().endswith(IMAGE_EXTENSIONS)]
    return rows


def find_dir(pattern, exclude_aug, root='/kaggle/input'):
    hits = [d for d, sub, _ in os.walk(root) if not (exclude_aug and 'aug' in d.lower())
            and any(pattern.match(s) for s in sub)]
    if len(hits) != 1:
        raise FileNotFoundError(f'expected one folder with {pattern.pattern} sub-folders, found {hits}')
    return hits[0]


def discover_folds(folds_dir):
    folds = []
    for fd in sorted((d for d in glob.glob(os.path.join(folds_dir, '*')) if FOLD_RE.match(os.path.basename(d))),
                     key=lambda d: int(re.sub(r'\D', '', os.path.basename(d)))):
        fold = {'name': os.path.basename(fd)}
        for sd in glob.glob(os.path.join(fd, '*')):
            key = SPLITS.get(os.path.basename(sd).lower())
            if key:
                fold[key] = list_images(sd)
        assert {'train', 'val', 'test'} <= set(fold), fd
        folds.append(fold)
    return folds


_md5, _ahash = {}, {}


def md5(path):
    if path not in _md5:
        with open(path, 'rb') as f:
            _md5[path] = hashlib.md5(f.read()).hexdigest()
    return _md5[path]


def ahash(path, grid=16):
    return ahash8(path)[0]


def ahash8(path, grid=16):
    """16 x 16 average hash of the image and of its 7 other flips/rotations (8 x 256 bits)"""
    h = md5(path)
    if h not in _ahash:
        g = np.asarray(Image.open(path).convert('L').resize((224, 224), Image.BICUBIC), dtype=np.float32)
        g = g.reshape(grid, 224 // grid, grid, 224 // grid).mean(axis=(1, 3))
        views = [np.rot90(g, k) for k in range(4)]
        views += [np.fliplr(v) for v in views]
        _ahash[h] = np.stack([(v > v.mean()).ravel() for v in views]).astype(np.float32)
    return _ahash[h]


def hamming_matrix(A8, B8):
    """minimum Hamming distance over the 8 flips/rotations of A against the identity view of B (len(A) x len(B))"""
    if len(A8) == 0 or len(B8) == 0:
        return np.full((len(A8), len(B8)), np.inf)
    B = B8[:, 0]
    return np.min([A8[:, t] @ (1 - B).T + (1 - A8[:, t]) @ B.T for t in range(A8.shape[1])], axis=0)


def min_hamming(A, B):
    """identity-view Hamming distance (kept for the threshold sensitivity table)"""
    if len(A) == 0 or len(B) == 0:
        return np.full(len(A), np.inf)
    return (A @ (1 - B).T + (1 - A) @ B.T).min(axis=1)


def cosine_matrix(fa, fb):
    a = fa / np.linalg.norm(fa, axis=1, keepdims=True)
    b = fb / np.linalg.norm(fb, axis=1, keepdims=True)
    return a @ b.T


class Similarity:
    """pairwise similarity of images keyed by MD5: dihedral aHash distance and embedding cosine (one or more models)"""
    def __init__(self, path_of, emb):
        self.path_of, self.emb = path_of, emb   # emb: {model: {md5: feature}}

    def ham(self, ka, kb):
        return hamming_matrix(np.stack([ahash8(self.path_of[k]) for k in ka]),
                              np.stack([ahash8(self.path_of[k]) for k in kb]))

    def cos(self, ka, kb, model=EMB_MODEL):
        e = self.emb[model]
        return cosine_matrix(np.stack([e[k] for k in ka]), np.stack([e[k] for k in kb]))

    def near(self, ka, kb, ham_t=NEAR_THRESHOLD, cos_t=EMB_THRESHOLD):
        """boolean matrix: same file, or aHash distance <= ham_t, or embedding cosine >= cos_t"""
        if not ka or not kb:
            return np.zeros((len(ka), len(kb)), bool)
        same = np.array([[a == b for b in kb] for a in ka])
        return same | (self.ham(ka, kb) <= ham_t) | (self.cos(ka, kb) >= cos_t)


def union_groups(keys, near):
    """connected components of the near-duplicate graph -> {key: group id}"""
    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in zip(*np.nonzero(np.triu(near, 1))):
        parent[find(i)] = find(j)
    return {k: find(i) for i, k in enumerate(keys)}


def screen(fold, sim):
    """remove from the validation split the copies of training images, and from the test split the copies of training
    or (kept) validation images; copy = same MD5, dihedral aHash distance <= NEAR_THRESHOLD, or embedding cosine >=
    EMB_THRESHOLD. Counts per criterion are reported."""
    report = {'fold': fold['name']}
    ref = [md5(p) for p, _ in fold['train']]
    for split in ('val', 'test'):
        ks = [md5(p) for p, _ in fold[split]]
        exact = np.array([k in set(ref) for k in ks])
        cand = [k for k, e in zip(ks, exact) if not e]
        ham = sim.ham(cand, ref).min(1) if cand else np.array([])
        cos = sim.cos(cand, ref).max(1) if cand else np.array([])
        by_hash, by_emb = ham <= NEAR_THRESHOLD, cos >= EMB_THRESHOLD
        drop = set(cand[i] for i in np.nonzero(by_hash | by_emb)[0]) | {k for k, e in zip(ks, exact) if e}
        fold[split] = [x for x, k in zip(fold[split], ks) if k not in drop]
        report.update({f'{split}_exact_removed': int(exact.sum()), f'{split}_hash_removed': int(by_hash.sum()),
                       f'{split}_emb_only_removed': int((by_emb & ~by_hash).sum())})
        ref = ref + [md5(p) for p, _ in fold[split]]   # the test split is screened against training + validation
    report.update({f'n_{s}': len(fold[s]) for s in ('train', 'val', 'test')})
    print(json.dumps(report))
    fold['report'] = report
    return fold


# =============================================================================
# A: frozen features
# =============================================================================
def as_tensor(out):
    """get_image_features returns a tensor in most transformers versions, a model output in some newer ones"""
    if hasattr(out, 'pooler_output') and out.pooler_output is not None:
        return out.pooler_output
    return out if hasattr(out, 'float') else out[0]


def load_extractor(name, device):
    import torch
    _, lib, mid, extra = PANEL[name]
    if lib == 'timm':
        import timm
        kw = {'img_size': extra['img_size']} if extra.get('img_size') else {}
        model = timm.create_model(mid, pretrained=True, num_classes=0, **kw).eval().to(device)
        cfg = timm.data.resolve_model_data_config(model)
        if extra.get('input'):
            cfg['input_size'] = (3, extra['input'], extra['input'])
        cfg['crop_pct'] = 1.0  # whole image, no centre crop (lesions reach the borders)
        tf = timm.data.create_transform(**cfg, is_training=False)
        return lambda imgs: model(torch.stack([tf(i) for i in imgs]).to(device))
    if lib == 'hf':
        from transformers import AutoImageProcessor, AutoModel
        model = AutoModel.from_pretrained(mid).eval().to(device)
        proc = AutoImageProcessor.from_pretrained(mid)
        return lambda imgs: as_tensor(model.get_image_features(**proc(images=imgs, return_tensors='pt').to(device)))
    if lib == 'openclip':
        import open_clip
        model, _, tf = open_clip.create_model_and_transforms(mid)
        model = model.eval().to(device)
        return lambda imgs: model.encode_image(torch.stack([tf(i) for i in imgs]).to(device))
    raise ValueError(name)


def extract(name, paths, device):
    """features of every unique image (keyed by MD5); None if the model cannot be loaded"""
    import torch
    try:
        t0 = time.time()
        fn = load_extractor(name, device)
        todo = {}
        for p in paths:
            todo.setdefault(md5(p), p)
        keys, feats = list(todo), {}
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device == 'cuda'):
            for i in range(0, len(keys), BATCH):
                batch = keys[i:i + BATCH]
                f = fn([Image.open(todo[k]).convert('RGB') for k in batch]).float().cpu().numpy()
                feats.update(zip(batch, f))
        print(f'  {name:16s} ({PANEL[name][0]}): {len(keys)} images in {time.time() - t0:.0f}s, dim {f.shape[1]}')
    except Exception as e:  # licence gate, missing weights, library too old
        if name in REQUIRED:
            raise
        print(f'  {name:16s} SKIPPED: {type(e).__name__}: {str(e).strip().splitlines()[0][:200] if str(e).strip() else ""}')
        return None
    finally:
        fn = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return feats


# =============================================================================
# Metrics and calibration
# =============================================================================
def ece(probs, y, bins=ECE_BINS):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return total


def metrics(y, probs):
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                                 roc_auc_score)
    pred = probs.argmax(1)
    present = sorted(set(y))
    p = probs[:, present] / probs[:, present].sum(1, keepdims=True)
    return {'accuracy': accuracy_score(y, pred), 'balanced_accuracy': balanced_accuracy_score(y, pred),
            'f1_macro': f1_score(y, pred, average='macro', labels=list(range(len(CLASSES))), zero_division=0),
            'mcc': matthews_corrcoef(y, pred),
            'auc_macro_ovr': roc_auc_score(y, p, multi_class='ovr', labels=present) if len(present) > 2 else np.nan,
            'ece': ece(probs, y)}


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits, y):
    from scipy.optimize import minimize_scalar
    nll = lambda T: -np.log(softmax(logits / T)[np.arange(len(y)), y] + 1e-12).mean()
    return minimize_scalar(nll, bounds=(0.05, 20), method='bounded').x


def full_logits(clf, X):
    out = np.full((len(X), len(CLASSES)), -1e4)
    out[:, clf.classes_] = clf.decision_function(X)
    return out


def linear_probe(Xtr, ytr, Xva, yva, Xte):
    """C chosen on validation balanced accuracy, temperature fitted on validation; returns raw test probabilities and
    calibrated validation and test probabilities"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    best = None
    for C in C_GRID:
        clf = LogisticRegression(C=C, max_iter=5000, class_weight='balanced', random_state=0).fit(Xtr, ytr)
        s = balanced_accuracy_score(yva, clf.predict(Xva))
        if best is None or s > best[0]:
            best = (s, C, clf)
    clf = best[2]
    lva, lte = full_logits(clf, Xva), full_logits(clf, Xte)
    T = fit_temperature(lva, yva)
    return softmax(lte), softmax(lva / T), softmax(lte / T), {'C': best[1], 'T': T}



def holm(pvals):
    pvals = np.asarray(pvals, dtype=float)
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def mcnemar(correct_a, correct_b):
    from scipy.stats import binomtest
    b, c = int((correct_a & ~correct_b).sum()), int((~correct_a & correct_b).sum())
    return 1.0 if b + c == 0 else binomtest(min(b, c), b + c, 0.5).pvalue



def selective(probs, y):
    conf, correct = probs.max(1), probs.argmax(1) == y
    correct = correct[np.argsort(-conf, kind='stable')]
    n = len(y)
    out = {f'acc refer {int(r * 100)}%': correct[:max(1, int(round(n * (1 - r))))].mean() for r in REFER}
    out['AURC'] = np.mean(1 - np.cumsum(correct) / np.arange(1, n + 1))
    return out




# =============================================================================
# Pilot 4
# =============================================================================
def get_features(name, originals, device):
    """features keyed by image MD5: every cached file of earlier runs is merged and only the missing images are
    extracted; the merged features are saved in OUT"""
    need = {md5(p): p for p in originals}
    hits = sorted({f for root in FEATURE_DIRS for f in glob.glob(os.path.join(root, '**', f'features_{name}.npz'),
                                                                   recursive=True)})
    feats = {}
    for f in hits:
        try:
            z = np.load(f)
            feats.update({k: v for k, v in zip(z['keys'], z['feats']) if k not in feats})
        except Exception as e:
            print(f'  {name:16s} {f} unreadable ({type(e).__name__}), ignored')
    missing = [p for k, p in need.items() if k not in feats]
    print(f'  {name:16s} {len(need) - len(missing)} images from {len(hits)} cached file(s), {len(missing)} to extract')
    if missing:
        new = extract(name, missing, device)
        if new is None:
            return None
        feats.update(new)
        np.savez(os.path.join(OUT, f'features_{name}.npz'), keys=np.array(list(feats)),
                 feats=np.stack(list(feats.values())))
    return {k: feats[k] for k in need}


GROUP = {}   # MD5 -> near-duplicate group of the MSLD originals (filled in S1)


def inner_splits(X, y, groups=None):
    """stratified inner folds; images of the same near-duplicate group always fall in the same inner fold"""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    if groups is None:
        return list(StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=0).split(X, y))
    return list(StratifiedGroupKFold(INNER_FOLDS, shuffle=True, random_state=0).split(X, y, groups))


def groups_of(ks):
    return np.array([GROUP.get(k, k) for k in ks]) if GROUP else None


def probe_clean(Xtr, ytr, Xva, Xte, groups=None):
    """C chosen on out-of-fold balanced accuracy inside the training split, temperature fitted on the out-of-fold
    logits; the validation split is not touched. Returns raw test, calibrated validation and test probabilities, and
    info with C, T and the inner out-of-fold balanced accuracy (used for nested configuration selection)"""
    from joblib import Parallel, delayed
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler
    splits = inner_splits(Xtr, ytr, groups)

    def oof_part(C, tr, te):
        sc = StandardScaler().fit(Xtr[tr])
        clf = LogisticRegression(C=C, max_iter=5000, class_weight='balanced', random_state=0)
        clf.fit(sc.transform(Xtr[tr]), ytr[tr])
        return C, te, full_logits(clf, sc.transform(Xtr[te]))

    parts = Parallel(n_jobs=-1)(delayed(oof_part)(C, tr, te) for C in C_GRID for tr, te in splits)
    oof = {C: np.zeros((len(ytr), len(CLASSES))) for C in C_GRID}
    for C, te, lg in parts:
        oof[C][te] = lg
    score = {C: balanced_accuracy_score(ytr, oof[C].argmax(1)) for C in C_GRID}
    C = max(C_GRID, key=lambda c: (score[c], -c))  # ties -> stronger regularisation
    T = fit_temperature(oof[C], ytr)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=C, max_iter=5000, class_weight='balanced', random_state=0).fit(sc.transform(Xtr), ytr)
    lva, lte = full_logits(clf, sc.transform(Xva)), full_logits(clf, sc.transform(Xte))
    return softmax(lte), softmax(lva / T), softmax(lte / T), {'C': C, 'T': T, 'inner': score[C]}


def lac_sets(p_cal, y_cal, p_test, alpha, mondrian):
    """split conformal prediction with the LAC score 1 - p_y; Mondrian = one threshold per class"""
    def quantile(scores):
        n = len(scores)
        if n == 0:
            return 1.0
        k = math.ceil((n + 1) * (1 - alpha))
        return 1.0 if k > n else np.sort(scores)[k - 1]
    scores = 1 - p_cal[np.arange(len(y_cal)), y_cal]
    if not mondrian:
        return p_test >= 1 - quantile(scores)
    q = np.array([quantile(scores[y_cal == k]) for k in range(len(CLASSES))])
    return p_test >= 1 - q[None, :]


def binary(y, p, thr=None):
    """mpox vs rest; positive = mpox predicted (argmax) or p_mpox >= thr"""
    from sklearn.metrics import roc_auc_score
    pos = y == MPOX
    flag = p.argmax(1) == MPOX if thr is None else p[:, MPOX] >= thr
    tp, fn = (flag & pos).sum(), (~flag & pos).sum()
    tn, fp = (~flag & ~pos).sum(), (flag & ~pos).sum()
    div = lambda a, b: a / b if b else np.nan
    return {'sensitivity': div(tp, tp + fn), 'specificity': div(tn, tn + fp), 'ppv': div(tp, tp + fp),
            'npv': div(tn, tn + fn), 'auc': roc_auc_score(pos, p[:, MPOX])}


def threshold_for_sensitivity(y, p, target):
    """largest threshold whose validation mpox sensitivity is at least the target"""
    s = np.sort(p[y == MPOX, MPOX])[::-1]
    return s[max(0, math.ceil(target * len(s)) - 1)] if len(s) else 0.5




def full_logits(clf, X):
    """decision function over all classes (classes absent from training get -1e4); binary models give [0, d]"""
    d = clf.decision_function(X)
    if d.ndim == 1:
        d = np.stack([np.zeros_like(d), d], 1)
    out = np.full((len(X), len(CLASSES)), -1e4)
    out[:, clf.classes_] = d
    return out



# =============================================================================
# Pilot 6: data of the external datasets
# =============================================================================
INPUT_ROOT = '/kaggle/input'
EXT_ROOTS = []   # folders of the external datasets (searched for skin-tone label files)
GENERIC_DIRS = {'images', 'image', 'img', 'imgs', 'data', 'dataset', 'original', 'original images', 'all', 'photos'}


def match_class(name):
    """class of a folder name, tolerant to case, '_', '-', ',' and a trailing 'images' (shared with pilots 1-5)"""
    name = re.sub(r'[\s_\-,]+', ' ', name.strip().lower()).strip()
    name = re.sub(r'\s*(images?|imgs?|photos?)$', '', name).strip()
    return next((c for c in CLASSES if c.lower() == name), ALIASES.get(name))


SPECIAL_ROOTS = ('datasets', 'competitions', 'models', 'notebooks', 'kernels')


def dataset_key(path):
    parts = os.path.relpath(path, INPUT_ROOT).split(os.sep)
    n = 3 if parts[0] in SPECIAL_ROOTS else 1
    return os.path.join(INPUT_ROOT, *parts[:n])


def class_images(root):
    """(path, folder name) of every image in a folder that directly contains images; 'aug' folders are skipped"""
    rows = []
    for d, sub, files in os.walk(root):
        sub[:] = sorted(s for s in sub if 'aug' not in s.lower())
        imgs = sorted(f for f in files if f.lower().endswith(IMAGE_EXTENSIONS))
        if imgs and d != root:
            rows += [(os.path.join(d, f), os.path.basename(d)) for f in imgs]
    return rows


def external_datasets(msld_dir):
    """{dataset name: [(path, label or -1, class name)]}; a dataset needs at least two folders named like MSLD
    classes. Folders with other names (e.g. acne) are kept as non-mpox classes outside MSLD."""
    if EXTERNAL_DIRS:
        roots = list(EXTERNAL_DIRS)
    else:
        roots = set()
        for d, sub, _ in os.walk(INPUT_ROOT):
            rel = os.path.relpath(d, INPUT_ROOT)
            depth = 0 if rel == '.' else rel.count(os.sep) + 1
            want = 3 if rel.split(os.sep)[0] in SPECIAL_ROOTS else 1
            if depth >= want:
                roots.add(d)
                sub[:] = []
        roots = sorted(roots - {dataset_key(msld_dir)})
    out, EXT_ROOTS[:] = {}, []
    for root in roots:
        if not os.path.isdir(root):
            print(f'  WARNING: {root} does not exist (check Add Input and the path in EXTERNAL_DIRS)')
            continue
        EXT_ROOTS.append(root)
        search = [root]
        rows = class_images(root)
        zips = sorted(glob.glob(os.path.join(root, '**', '*.zip'), recursive=True))
        if zips and not any(match_class(n) for _, n in rows):   # images still packed in a zip inside the dataset
            import zipfile
            dest = os.path.join(OUT, 'unzipped', os.path.basename(root.rstrip(os.sep)))
            for z in zips:
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(dest)
            print(f'  {root}: unpacked {len(zips)} zip file(s) to {dest}')
            rows = class_images(dest)
            EXT_ROOTS.append(dest)
            search.append(dest)
        if not rows:
            print(f'  WARNING: no images found in {root}')
        if rows and len({match_class(n) for _, n in rows} - {None}) < 2:   # labels in a CSV instead of folders
            got = csv_labels(search, rows)
            if got:
                rows = got
            else:
                print(f'  WARNING: {root}: no class folders and no label CSV recognised; folders: '
                      f'{sorted({n for _, n in rows})[:10]}')
        known = {n for _, n in rows if match_class(n)}
        if len({match_class(n) for n in known}) < 2:
            continue
        keep = []
        for p, n in rows:
            c = match_class(n)
            low = n.strip().lower()
            if c is None and (low in SPLITS or low in GENERIC_DIRS or FOLD_RE.match(low)):
                continue
            keep.append((p, CLASSES.index(c) if c else -1, c or n.strip().title()))
        out[os.path.basename(root.rstrip(os.sep))] = keep
    return out


def csv_labels(dirs, rows):
    """(path, class name) from a CSV that lists the image files and their diagnosis (e.g. MCSI metadata.csv);
    severity suffixes such as 'acne_l2' are merged ('acne')"""
    names = {os.path.basename(p).lower(): p for p, _ in rows}
    for f in sorted({x for r in dirs for x in glob.glob(os.path.join(r, '**', '*.csv'), recursive=True)}):
        try:
            t = pd.read_csv(f)
        except Exception:
            continue
        for fc in t.columns:
            base = t[fc].map(lambda s: os.path.basename(str(s)).lower())
            if base.isin(names).mean() < 0.5:
                continue
            for lc in t.columns:
                if lc == fc or t[lc].nunique() > 20:
                    continue
                vals = t[lc].map(lambda s: re.sub(r'[\s_-]*(l|lvl|level)\s*\d+$', '', str(s).strip(), flags=re.I))
                if len({match_class(v) for v in vals} - {None}) >= 2:
                    print(f'  labels from {f} (file column {fc!r}, label column {lc!r})')
                    out = [(names[bb], v) for bb, v in zip(base, vals) if bb in names]
                    known = {v.lower() for v in vals}
                    extra = []
                    for bb, p in names.items():   # files missing from the CSV (e.g. MCSI acne_lvl1_1.png vs acne_l1)
                        if bb in set(base):
                            continue
                        stem = re.sub(r'[\s_-]*\d+$', '', os.path.splitext(bb)[0])
                        stem = re.sub(r'[\s_-]*(l|lvl|level)\s*\d+$', '', stem, flags=re.I)
                        if stem in known:
                            extra.append((p, stem))
                    if extra:
                        print(f'  {len(extra)} images not listed in {os.path.basename(f)} labelled from their file '
                              f'name: {sorted({s for _, s in extra})}')
                    return out + extra
    return None


def tone_labels(root_files):
    """skin-tone labels shipped with a dataset (e.g. MCSI v2 'skin_tone_labels.csv': Filename, ITA, CLS, Type), matched
    by unique file name. Returns {file name: 'light'/'dark'} and {file name: ITA of the dataset authors}"""
    names = pd.Series([os.path.basename(p).lower() for p in root_files])
    unique = set(names[~names.duplicated(keep=False)])
    labels, itas = {}, {}
    for f in sorted({x for r in EXT_ROOTS for x in glob.glob(os.path.join(r, '**', '*.csv'), recursive=True)}):
        try:
            t = pd.read_csv(f)
        except Exception:
            continue
        low = lambda s: str(s).strip().lower()
        tone = [c for c in t.columns if t[c].nunique() <= 5 and set(t[c].map(low)) <= {'light', 'dark', 'nan'}
                and t[c].map(low).isin(['light', 'dark']).any()]
        ita = [c for c in t.columns if low(c) == 'ita']
        if not tone and not ita:
            continue
        for c in t.columns:
            base = t[c].map(lambda s: os.path.basename(str(s)).lower())
            if base.isin(unique).mean() > 0.5:
                for i, b in enumerate(base):
                    if b in unique:
                        if tone:
                            labels[b] = low(t[tone[0]].iloc[i])
                        if ita:
                            itas[b] = float(t[ita[0]].iloc[i])
                print(f'  skin-tone labels from {f} ({len(base[base.isin(unique)])} images)')
                break
    return labels, itas


# =============================================================================
# Pilot 6: objective image attributes and masks
# =============================================================================
STD_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                     14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
                     92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=float)
FILE_ATTRS = ['width', 'height', 'aspect', 'megapixels', 'bytes per pixel', 'jpeg quality', 'png']
PIXEL_ATTRS = ['brightness', 'saturation', 'sharpness', 'skin fraction', 'ITA', 'border brightness', 'border std']
ATTRS = FILE_ATTRS + PIXEL_ATTRS


def rgb_to_lab(a):
    """sRGB in [0, 1] -> CIE L*a*b* (D65)"""
    a = np.where(a > 0.04045, ((a + 0.055) / 1.055) ** 2.4, a / 12.92)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = a @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return 116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])


def skin_mask(a):
    """skin-coloured pixels, YCrCb rule (Chai & Ngan); crusts, eschars and deep-red lesions may fall outside it"""
    a = a.astype(np.float32)
    Y = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    Cr, Cb = (a[..., 0] - Y) * 0.713 + 128, (a[..., 2] - Y) * 0.564 + 128
    return (Cr >= 133) & (Cr <= 173) & (Cb >= 77) & (Cb <= 127) & (Y > 40)


def jpeg_quality(im):
    q = getattr(im, 'quantization', None)
    if not q:
        return np.nan
    t = np.array(list(q[0] if 0 in q else next(iter(q.values()))), dtype=float)
    s = 100 * t.sum() / STD_LUMA.sum()
    return float(np.clip((200 - s) / 2 if s <= 100 else 5000 / s, 1, 100))


def attributes(path):
    im = Image.open(path)
    w, h = im.size
    fmt, qual = (im.format or '').upper(), jpeg_quality(im)
    rgb = im.convert('RGB')
    rgb.thumbnail((512, 512))
    a = np.asarray(rgb)
    L, _, B = rgb_to_lab(a / 255.0)
    f = a / 255.0
    mx, mn = f.max(2), f.min(2)
    lap = -4 * L[1:-1, 1:-1] + L[:-2, 1:-1] + L[2:, 1:-1] + L[1:-1, :-2] + L[1:-1, 2:]
    m = skin_mask(a)
    bw = max(1, int(0.05 * min(L.shape)))
    ring = np.ones(L.shape, bool)
    ring[bw:-bw, bw:-bw] = False
    return {'width': w, 'height': h, 'aspect': w / h, 'megapixels': w * h / 1e6,
            'bytes per pixel': os.path.getsize(path) / (w * h), 'jpeg quality': qual, 'png': float(fmt == 'PNG'),
            'brightness': L.mean(), 'saturation': np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0).mean(),
            'sharpness': lap.var(), 'skin fraction': m.mean(),
            'ITA': float(np.median(np.degrees(np.arctan2(L[m] - 50, B[m])))) if m.mean() >= 0.02 else np.nan,
            'border brightness': L[ring].mean(), 'border std': L[ring].std()}


def ita_variants(path):
    """lesion-robust ITA estimates: (a) skin pixels in a border ring of 15% of the image size, where the surrounding
    unaffected skin usually is; (b) skin pixels after removing the darkest quarter (crusts, eschar) and the reddest
    quarter (erythema, lesions) of the skin pixels"""
    rgb = Image.open(path).convert('RGB')
    rgb.thumbnail((512, 512))
    a = np.asarray(rgb)
    L, A, B = rgb_to_lab(a / 255.0)
    m = skin_mask(a)
    bw = max(1, int(0.15 * min(L.shape)))
    ring = np.ones(L.shape, bool)
    ring[bw:-bw, bw:-bw] = False
    ita = lambda mm: float(np.median(np.degrees(np.arctan2(L[mm] - 50, B[mm])))) if mm.mean() >= 0.01 else np.nan
    out = {'ITA border': ita(m & ring)}
    if m.mean() >= 0.02:
        keep = m & (L >= np.percentile(L[m], 25)) & (A <= np.percentile(A[m], 75))
        out['ITA trimmed'] = ita(keep)
    else:
        out['ITA trimmed'] = np.nan
    return out


def ita_group(v):
    if not np.isfinite(v):
        return 'unknown (< 2% skin pixels)'
    return next(name for lo, name in ITA_GROUPS if v > lo)


def mask_of(a, variant, seed=0):
    """boolean mask of the grey-filled pixels of a variant (for the masked-area report)"""
    from scipy.ndimage import binary_dilation
    h, w = a.shape[:2]
    if variant == 'centre masked':
        m = np.zeros((h, w), bool)
        s = math.sqrt(CENTRE_AREA)
        dh, dw = int(round(h * (1 - s) / 2)), int(round(w * (1 - s) / 2))
        m[dh:h - dh, dw:w - dw] = True
        return m
    if variant == 'skin masked':
        return binary_dilation(skin_mask(a), iterations=3)
    if variant == 'background masked':
        return ~skin_mask(a)
    if variant.startswith('random'):
        target = (mask_of(a, 'skin masked') if 'skin' in variant else mask_of(a, 'background masked')).mean()
        r = np.random.default_rng(seed)
        m = np.zeros((h, w), bool)
        ys, xs = np.linspace(0, h, 17).astype(int), np.linspace(0, w, 17).astype(int)
        for b in r.permutation(256):
            if m.mean() >= target:
                break
            i, j = divmod(int(b), 16)
            m[ys[i]:ys[i + 1], xs[j]:xs[j + 1]] = True
        return m
    raise ValueError(variant)


def masked(path, variant):
    from scipy.ndimage import binary_dilation
    a = np.array(Image.open(path).convert('RGB'))
    if variant.startswith('random'):
        a[mask_of(a, variant, seed=int(md5(path)[:8], 16))] = GREY
        return Image.fromarray(a)
    if variant == 'centre masked':
        h, w = a.shape[:2]
        s = math.sqrt(CENTRE_AREA)
        dh, dw = int(round(h * (1 - s) / 2)), int(round(w * (1 - s) / 2))
        a[dh:h - dh, dw:w - dw] = GREY
    elif variant == 'skin masked':
        a[binary_dilation(skin_mask(a), iterations=3)] = GREY
    elif variant == 'background masked':
        a[~skin_mask(a)] = GREY
    else:
        raise ValueError(variant)
    return Image.fromarray(a)


def features_for(name, sets, device):
    """{tag: {key: feature}} for {tag: [(key, image loader)]}; the model is loaded once, every set cached on disk"""
    import torch
    out, todo = {}, {}
    for tag, items in sets.items():
        fname = f'feat6_{name}_{re.sub(r"\W+", "_", tag)}.npz'
        cache = os.path.join(OUT, fname)
        cached = None
        prev = sorted({os.path.dirname(f) for f in glob.glob(os.path.join('/kaggle/input', '**', fname), recursive=True)})
        for d in [OUT] + PREVIOUS_OUT + prev:   # reuse features of earlier runs when they cover every image
            if cached is None and os.path.exists(os.path.join(d, fname)):
                z = np.load(os.path.join(d, fname))
                cached = dict(zip(z['keys'], z['feats']))
                if not {k for k, _ in items} <= set(cached):
                    cached = None
        if cached is not None and {k for k, _ in items} <= set(cached):
            out[tag] = cached
        elif items:
            todo[tag] = (dict(items), cache)
    if not todo:
        return out
    try:
        fn = load_extractor(name, device)
    except Exception as e:
        if name in REQUIRED:
            raise
        print(f'  {name:16s} SKIPPED: {type(e).__name__}: {str(e).strip()[:200]}')
        return out
    try:
        for tag, (items, cache) in todo.items():
            t0, keys, feats = time.time(), list(items), {}
            with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device == 'cuda'):
                for i in range(0, len(keys), BATCH):
                    b = keys[i:i + BATCH]
                    feats.update(zip(b, fn([items[k]() for k in b]).float().cpu().numpy()))
            np.savez(cache, keys=np.array(keys), feats=np.stack([feats[k] for k in keys]))
            out[tag] = feats
            print(f'  {name:16s} {tag}: {len(keys)} images in {time.time() - t0:.0f}s', flush=True)
    finally:
        fn = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return out


# =============================================================================
# Pilot 6: models and metrics
# =============================================================================
def attr_probs(Xtr, ytr, Xte):
    """gradient boosting on the image attributes only (missing values allowed), fixed hyper-parameters"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, class_weight='balanced',
                                         random_state=0).fit(Xtr, ytr)
    out = np.zeros((len(Xte), len(CLASSES)))
    out[:, clf.classes_] = clf.predict_proba(Xte)
    return out


def probe_full(X, y, groups=None):
    """as probe_clean, on a training set: C and temperature by inner cross-validation. Returns a predictor of
    calibrated probabilities (a fixed model that can be applied to any later features), the calibrated out-of-fold
    probabilities and the hyperparameters"""
    from joblib import Parallel, delayed
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler
    splits = inner_splits(X, y, groups)

    def oof_part(C, tr, te):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, max_iter=5000, class_weight='balanced', random_state=0)
        clf.fit(sc.transform(X[tr]), y[tr])
        return C, te, full_logits(clf, sc.transform(X[te]))

    parts = Parallel(n_jobs=-1)(delayed(oof_part)(C, tr, te) for C in C_GRID for tr, te in splits)
    oof = {C: np.zeros((len(y), len(CLASSES))) for C in C_GRID}
    for C, te, lg in parts:
        oof[C][te] = lg
    score = {C: balanced_accuracy_score(y, oof[C].argmax(1)) for C in C_GRID}
    C = max(C_GRID, key=lambda c: (score[c], -c))
    T = fit_temperature(oof[C], y)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=5000, class_weight='balanced', random_state=0).fit(sc.transform(X), y)
    return (lambda Xn: softmax(full_logits(clf, sc.transform(Xn)) / T)), softmax(oof[C] / T), {'C': C, 'T': T}


def pair_scores(y, p):
    m = np.isin(y, [CHICKENPOX, MPOX])
    return (y[m] == MPOX), p[m, MPOX] / (p[m, MPOX] + p[m, CHICKENPOX] + 1e-12)


def safe_auc(pos, s):
    """ROC AUC by the rank-sum formula (ties get mid-ranks); NaN when one class is absent"""
    from scipy.stats import rankdata
    pos = np.asarray(pos, bool)
    n1 = int(pos.sum())
    n0 = len(pos) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


_members = {}


def boot_idx(n, rng, clusters=None):
    """bootstrap resample of n observations; with clusters, whole clusters (e.g. an image tested in several folds,
    or a group of near-duplicate images) are resampled together"""
    if clusters is None:
        return rng.integers(0, n, n)
    clusters = np.asarray(clusters).astype(str)
    key = hashlib.md5(('|'.join(clusters)).encode()).hexdigest()
    if key not in _members:
        _, inv, cnt = np.unique(clusters, return_inverse=True, return_counts=True)
        _members[key] = np.split(np.argsort(inv, kind='stable'), np.cumsum(cnt)[:-1])
    members = _members[key]
    pick = rng.integers(0, len(members), len(members))
    return np.concatenate([members[j] for j in pick])


def boot_many(fns, n, rng, clusters=None):
    """values of several statistics on the full sample and on the same BOOTSTRAP resamples (B x len(fns))"""
    full = np.array([f(np.arange(n)) for f in fns], float)
    reps = np.full((BOOTSTRAP, len(fns)), np.nan)
    for b in range(BOOTSTRAP):
        i = boot_idx(n, rng, clusters)
        reps[b] = [f(i) for f in fns]
    return full, reps


def rep_ci(v):
    v = v[np.isfinite(v)]
    return (np.percentile(v, 2.5), np.percentile(v, 97.5)) if len(v) > 20 else (np.nan, np.nan)


def rep_p(d):
    d = d[np.isfinite(d)]
    return min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) if len(d) > 20 else np.nan


def shift_mpox(p, b):
    """group-agnostic recalibration: add b to the mpox logit of every image"""
    lg = np.log(np.clip(p, 1e-12, 1))
    lg[:, MPOX] += b
    return softmax(lg)


def bias_for_fpr(p, y, target):
    """mpox logit bias whose argmax false-positive rate on the non-mpox images of (p, y) equals target (exact: each
    image turns mpox once the bias exceeds the gap between its largest other logit and its mpox logit)"""
    lg = np.log(np.clip(p[y != MPOX], 1e-12, 1))
    need = np.sort(np.delete(lg, MPOX, axis=1).max(1) - lg[:, MPOX])
    k = int(round(target * len(need)))
    if k <= 0:
        return float(min(0.0, need[0] - 1e-6))
    if k >= len(need):
        return float(need[-1] + 1e-6)
    return float((need[k - 1] + need[k]) / 2)


def thumb(path, size=200):
    im = Image.open(path).convert('RGB')
    im.thumbnail((size, size))
    canvas = Image.new('RGB', (size, size), (255, 255, 255))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return np.asarray(canvas)


def pair_sheet(pairs, fname, title, ncol=3):
    """contact sheet of image pairs [(path a, path b, caption)] for visual checking of duplicate thresholds"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not pairs:
        return
    nrow = math.ceil(len(pairs) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 1.9 * nrow), squeeze=False)
    for ax in axes.ravel():
        ax.axis('off')
    for ax, (pa, pb, cap) in zip(axes.ravel(), pairs):
        ax.imshow(np.concatenate([thumb(pa), np.full((200, 8, 3), 255, np.uint8), thumb(pb)], 1))
        ax.set_title(cap, fontsize=6)
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)
    plt.close(fig)


def image_sheet(items, fname, ncol=5):
    """numbered contact sheet [(id, path)] for manual skin-tone rating"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    nrow = math.ceil(len(items) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.2 * ncol, 2.4 * nrow), squeeze=False)
    for ax in axes.ravel():
        ax.axis('off')
    for ax, (i, pth) in zip(axes.ravel(), items):
        ax.imshow(thumb(pth, 300))
        ax.set_title(str(i), fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=150)
    plt.close(fig)


def duplicate_sensitivity(folds, sim):
    """before screening: number of validation images flagged as copies of training images and of test images flagged
    as copies of training or validation images, for each criterion and threshold, summed over the folds"""
    count, n = {}, {'val': 0, 'test': 0}

    def add(crit, thr, split, k):
        count.setdefault((crit, thr), {'val': 0, 'test': 0})[split] += int(k)
    for f in folds:
        tr = [md5(p) for p, _ in f['train']]
        va = [md5(p) for p, _ in f['val']]
        for split, ks, ref in (('val', va, tr), ('test', [md5(p) for p, _ in f['test']], tr + va)):
            n[split] += len(ks)
            ex = np.array([k in set(ref) for k in ks])
            hd = sim.ham(ks, ref).min(1)
            hi = min_hamming(np.stack([ahash8(sim.path_of[k])[0] for k in ks]),
                             np.stack([ahash8(sim.path_of[k])[0] for k in ref]))
            add('exact MD5', '', split, ex.sum())
            for t in AHASH_GRID:
                add('aHash, identity view (submitted version)', t, split, (ex | (hi <= t)).sum())
                add('aHash, min over 8 flips/rotations', t, split, (ex | (hd <= t)).sum())
            for m in sim.emb:
                cs = sim.cos(ks, ref, m).max(1)
                for t in EMB_GRID:
                    add(f'cosine, {m}', t, split, (ex | (cs >= t)).sum())
            add(f'chosen: exact, or dihedral aHash <= {NEAR_THRESHOLD}, or {EMB_MODEL} cosine >= {EMB_THRESHOLD}', '',
                split, (ex | (hd <= NEAR_THRESHOLD) | (sim.cos(ks, ref).max(1) >= EMB_THRESHOLD)).sum())
            if split == 'test':   # the submitted version screened the test split against the training split only
                ex2 = np.array([k in set(tr) for k in ks])
                hi2 = min_hamming(np.stack([ahash8(sim.path_of[k])[0] for k in ks]),
                                  np.stack([ahash8(sim.path_of[k])[0] for k in tr]))
                add('submitted version: test vs training only, identity-view aHash', NEAR_THRESHOLD, 'test',
                    (ex2 | (hi2 <= NEAR_THRESHOLD)).sum())
    return pd.DataFrame([{'criterion': c, 'threshold': t,
                          'validation images flagged': f'{v["val"]} ({v["val"] / max(n["val"], 1) * 100:.1f}%)',
                          'test images flagged': f'{v["test"]} ({v["test"] / max(n["test"], 1) * 100:.1f}%)'}
                         for (c, t), v in count.items()])


def boot_ci(fn, n, rng, clusters=None):
    vals = []
    for _ in range(BOOTSTRAP):
        v = fn(boot_idx(n, rng, clusters))
        if np.isfinite(v):
            vals.append(v)
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if vals else (np.nan, np.nan)


def boot_diff(fn_a, fn_b, n, rng, clusters=None):
    """paired bootstrap of fn_b - fn_a on the same resamples: (difference, CI low, CI high, two-sided p)"""
    d = []
    for _ in range(BOOTSTRAP):
        i = boot_idx(n, rng, clusters)
        v = fn_b(i) - fn_a(i)
        if np.isfinite(v):
            d.append(v)
    d = np.array(d)
    full = np.arange(n)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) if len(d) else np.nan
    return fn_b(full) - fn_a(full), np.percentile(d, 2.5), np.percentile(d, 97.5), p


def evaluate(y, p, rng, thr=None, clusters=None, names=None):
    """y: MSLD class index or -1 (class outside MSLD, e.g. acne; counts as non-mpox). Primary multi-class metric:
    six-class accuracy on the images of MSLD classes (all six classes may be predicted). Secondary: accuracy with the
    prediction restricted to the classes present. Mpox metrics use every image. Images outside the MSLD classes are
    reported separately. Returns the row and the six-class correctness of the images of MSLD classes."""
    from sklearn.metrics import balanced_accuracy_score, f1_score
    known = y >= 0
    present = sorted(set(y[known]))
    yk = y[known]
    ck = None if clusters is None else np.asarray(clusters)[known]
    pred6 = p[known].argmax(1)
    correct6 = pred6 == yk
    pk = p[known][:, present] / p[known][:, present].sum(1, keepdims=True)
    predr = np.array(present)[pk.argmax(1)]
    correctr = predr == yk
    pos, flag = y == MPOX, p.argmax(1) == MPOX
    pp, ps = pair_scores(y, p)
    div = lambda a, b: a / b * 100 if b else np.nan
    lo, hi = boot_ci(lambda i: correct6[i].mean(), len(correct6), rng, ck)
    rlo, rhi = boot_ci(lambda i: correctr[i].mean(), len(correctr), rng, ck)
    auc = safe_auc(pos, p[:, MPOX])
    alo, ahi = boot_ci(lambda i: safe_auc(pos[i], p[i, MPOX]), len(y), rng, clusters)
    r = {'n': int(len(y)), 'n MSLD classes': int(known.sum()),
         'acc 6-class [95% CI]': f'{correct6.mean() * 100:.1f} [{lo * 100:.1f}, {hi * 100:.1f}] '
                                 f'({int(correct6.sum())}/{len(correct6)})',
         'bal_acc 6-class': f'{balanced_accuracy_score(yk, pred6) * 100:.1f}',
         'f1 6-class': f'{f1_score(yk, pred6, labels=present, average="macro", zero_division=0) * 100:.1f}',
         'acc restricted [95% CI]': f'{correctr.mean() * 100:.1f} [{rlo * 100:.1f}, {rhi * 100:.1f}]',
         'mpox sens/spec': f'{div((flag & pos).sum(), pos.sum()):.1f}/{div((~flag & ~pos).sum(), (~pos).sum()):.1f} '
                           f'({int(pos.sum())}/{int((~pos).sum())})',
         'mpox AUC [95% CI]': f'{auc:.3f} [{alo:.3f}, {ahi:.3f}]' if np.isfinite(auc) else '',
         'Mpox-vs-Chickenpox AUC': f'{safe_auc(pp, ps):.3f}' if len(pp) else '',
         'ece 6-class': f'{ece(p[known], yk) * 100:.1f}'}
    if (~known).any():
        po = p[~known].argmax(1)
        r['outside MSLD: called mpox'] = fmt_rate(int((po == MPOX).sum()), int((~known).sum()))
        r['outside MSLD: called chickenpox'] = fmt_rate(int((po == CHICKENPOX).sum()), int((~known).sum()))
    if thr is not None:
        f2 = p[:, MPOX] >= thr
        r['sens/spec at MSLD 95%-sens threshold'] = (f'{div((f2 & pos).sum(), pos.sum()):.1f}/'
                                                     f'{div((~f2 & ~pos).sum(), (~pos).sum()):.1f}')
    return r, correct6


def figures6(ext_conf, ita_rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['STIXGeneral'], 'mathtext.fontset': 'stix',
                         'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False})
    if ext_conf:
        fig, axes = plt.subplots(1, len(ext_conf), figsize=(3.4 * len(ext_conf), 3.0), squeeze=False)
        for ax, (name, t) in zip(axes[0], ext_conf.items()):
            M = t[CLASSES].to_numpy(float)
            R = M / np.maximum(M.sum(1, keepdims=True), 1)
            ax.imshow(R, cmap='Blues', vmin=0, vmax=1)
            for i in range(M.shape[0]):
                for j in range(M.shape[1]):
                    if M[i, j]:
                        ax.text(j, i, int(M[i, j]), ha='center', va='center', fontsize=7,
                                color='white' if R[i, j] > 0.6 else '#222222')
            ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=40, ha='right')
            ax.set_yticks(range(len(t)), [f'{c} (n={n})' for c, n in zip(t['true class'], t['n'])])
            ax.set(title=name, xlabel='predicted (model trained on MSLD)')
            ax.spines[:].set_visible(False)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, 'fig_external_confusion.png'), dpi=DPI)
        plt.close(fig)
    d = pd.DataFrame(ita_rows).dropna(subset=['ITA'])
    sources = list(dict.fromkeys(d['source']))
    classes = [c for c in CLASSES if c in set(d['class'])] + sorted(set(d['class']) - set(CLASSES))
    fig, ax = plt.subplots(figsize=(max(4.0, 0.9 * len(classes) * len(sources) / 2 + 2), 3.0))
    width = 0.8 / len(sources)
    shades = ['#555555', '#E69F00', '#56B4E9', '#009E73', '#CC79A7']
    for k, s in enumerate(sources):
        data = [d[(d['source'] == s) & (d['class'] == c)]['ITA'].to_numpy() for c in classes]
        pos = [i + (k - (len(sources) - 1) / 2) * width for i in range(len(classes))]
        keep = [(x, p) for x, p in zip(data, pos) if len(x)]
        if keep:
            bp = ax.boxplot([x for x, _ in keep], positions=[p for _, p in keep], widths=width * 0.9,
                            patch_artist=True, showfliers=False, medianprops={'color': '#222222'})
            for b in bp['boxes']:
                b.set(facecolor=shades[k % len(shades)], alpha=0.7)
        ax.plot([], [], 's', color=shades[k % len(shades)], label=s)
    for lo, _ in ITA_GROUPS[:-1]:
        ax.axhline(lo, color='#999999', lw=0.6, ls='--')
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha='right')
    ax.set(ylabel='skin tone, ITA (degrees)')
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_ita_by_class.png'), dpi=DPI)
    plt.close(fig)


# =============================================================================
# Pilot 7: skin-tone variants of the images
# =============================================================================
def lab_to_rgb(L, A, B):
    fy = (L + 16) / 116
    f = np.stack([fy + A / 500, fy, fy - B / 200], -1)
    xyz = np.where(f > 0.206893, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1.0, 1.08883])
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    lin = np.clip(xyz @ np.linalg.inv(M).T, 0, 1)
    return np.where(lin > 0.0031308, 1.055 * lin ** (1 / 2.4) - 0.055, 12.92 * lin)


def variant(path, kind):
    from PIL import ImageOps
    im = Image.open(path).convert('RGB')
    if kind == 'original':
        return im
    if kind == 'grey':
        return ImageOps.equalize(im.convert('L')).convert('RGB')
    dL, fb = TONE_SHIFT[kind]
    L, A, B = rgb_to_lab(np.asarray(im) / 255.0)
    rgb = lab_to_rgb(np.clip(L + dL, 0, 100), A, B * fb)
    return Image.fromarray((rgb * 255).round().astype(np.uint8))


def probe7(X, y, tests, aug=(), w=None, groups=None):
    """linear probe as probe_clean (C and temperature by inner 5-fold CV inside the training images), with optional
    augmented copies of the training images (kept in the same inner fold as their original) and sample weights.
    Returns calibrated probabilities for every array in tests and the calibrated out-of-fold probabilities"""
    from joblib import Parallel, delayed
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler
    splits = inner_splits(X, y, groups)

    def fit(C, idx):
        Xs = np.concatenate([X[idx]] + [a[idx] for a in aug])
        ys = np.tile(y[idx], 1 + len(aug))
        ws = None if w is None else np.tile(w[idx], 1 + len(aug))
        sc = StandardScaler().fit(Xs)
        clf = LogisticRegression(C=C, max_iter=5000, class_weight=None if w is not None else 'balanced',
                                 random_state=0).fit(sc.transform(Xs), ys, sample_weight=ws)
        return sc, clf

    def oof_part(C, tr, te):
        sc, clf = fit(C, tr)
        return C, te, full_logits(clf, sc.transform(X[te]))

    parts = Parallel(n_jobs=-1)(delayed(oof_part)(C, tr, te) for C in C_GRID for tr, te in splits)
    oof = {C: np.zeros((len(y), len(CLASSES))) for C in C_GRID}
    for C, te, lg in parts:
        oof[C][te] = lg
    score = {C: balanced_accuracy_score(y, oof[C].argmax(1)) for C in C_GRID}
    C = max(C_GRID, key=lambda c: (score[c], -c))
    T = fit_temperature(oof[C], y)
    sc, clf = fit(C, np.arange(len(y)))
    return [softmax(full_logits(clf, sc.transform(t)) / T) for t in tests], softmax(oof[C] / T)


def tone_weights(y, groups):
    """every (class x skin-tone group) cell gets the same total weight; mean weight 1"""
    cell = np.array([f'{a}|{b}' for a, b in zip(y, groups)])
    u, inv, cnt = np.unique(cell, return_inverse=True, return_counts=True)
    w = 1.0 / cnt[inv]
    return w / w.mean()


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def fmt_rate(k, n):
    p, lo, hi = wilson(k, n)
    return f'{p * 100:.1f} [{lo * 100:.0f}-{hi * 100:.0f}] ({k}/{n})' if n else ''


# =============================================================================
# B: LoRA fine-tuning
# =============================================================================
def lora_encoder(name, device):
    """vision tower of a transformers CLIP/SigLIP model with LoRA adapters; returns (encoder, size, mean, std)"""
    import torch
    from torch import nn
    from transformers import AutoImageProcessor, AutoModel
    mid = PANEL[name][2]
    model = AutoModel.from_pretrained(mid)
    ip = AutoImageProcessor.from_pretrained(mid)
    size = model.config.vision_config.image_size

    class LoRALinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.A = nn.Parameter(torch.empty(LORA['rank'], base.in_features))
            self.B = nn.Parameter(torch.zeros(base.out_features, LORA['rank']))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            self.drop, self.scale = nn.Dropout(LORA['dropout']), LORA['alpha'] / LORA['rank']

        def forward(self, x):
            return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale

    class Encoder(nn.Module):
        def __init__(self, vision, proj):
            super().__init__()
            self.vision, self.proj = vision, proj

        def forward(self, x):
            z = self.vision(pixel_values=x).pooler_output
            return self.proj(z) if self.proj is not None else z

    enc = Encoder(model.vision_model, getattr(model, 'visual_projection', None))
    del model
    for p in enc.parameters():
        p.requires_grad = False
    targets = [(parent, attr) for parent in enc.modules() for attr, child in parent.named_children()
               if attr in LORA['targets'] and isinstance(child, nn.Linear)
               and not isinstance(parent, nn.MultiheadAttention)]  # SigLIP's pooling head uses fused weights
    assert targets, f'no LoRA target modules found in {name}'
    for parent, attr in targets:
        setattr(parent, attr, LoRALinear(getattr(parent, attr)))
    return enc.to(device), size, list(ip.image_mean), list(ip.image_std)


class ImageSet:
    def __init__(self, rows, tf):
        self.rows, self.tf = rows, tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        p, c = self.rows[i]
        return self.tf(Image.open(p).convert('RGB')), c


def train_lora(name, fold, seed, device):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision import transforms as T
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    t0 = time.time()
    enc, size, mean, std = lora_encoder(name, device)
    norm = T.Normalize(mean, std)
    train_tf = T.Compose([T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25)), T.RandomHorizontalFlip(),
                          T.RandomVerticalFlip(), T.ColorJitter(0.2, 0.2, 0.1, 0.02), T.ToTensor(), norm])
    eval_tf = T.Compose([T.Resize((size, size)), T.ToTensor(), norm])
    gen = torch.Generator().manual_seed(seed)
    loader = lambda rows, tf, shuffle, bs: DataLoader(ImageSet(rows, tf), batch_size=bs, shuffle=shuffle,
                                                       num_workers=WORKERS, generator=gen, drop_last=shuffle and
                                                       len(rows) > bs, pin_memory=device == 'cuda')
    train_dl = loader(fold['train'], train_tf, True, LORA['batch'])
    eval_dl = {s: loader(fold[s], eval_tf, False, BATCH) for s in ('val', 'test')}
    with torch.no_grad():
        dim = enc(torch.zeros(1, 3, size, size, device=device)).shape[-1]
    head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, len(CLASSES))).to(device)
    ytr = np.array([c for _, c in fold['train']])
    w = torch.tensor(len(ytr) / (len(CLASSES) * np.maximum(np.bincount(ytr, minlength=len(CLASSES)), 1)),
                     dtype=torch.float32, device=device)
    train_loss = nn.CrossEntropyLoss(weight=w, label_smoothing=LORA['label_smoothing'])
    val_loss = nn.CrossEntropyLoss(weight=w)
    lora_params = [p for p in enc.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{'params': lora_params, 'lr': LORA['lr']},
                             {'params': head.parameters(), 'lr': LORA['head_lr']}], weight_decay=LORA['weight_decay'])
    steps_per_epoch = max(1, len(train_dl) // LORA['accumulate'])
    total, warm = steps_per_epoch * LORA['max_epochs'], steps_per_epoch * LORA['warmup_epochs']
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler('cuda', enabled=device == 'cuda')
    amp = lambda: torch.autocast(device_type='cuda', dtype=torch.float16, enabled=device == 'cuda')
    trainable = lambda: {k: v.detach().clone() for k, v in list(enc.state_dict().items()) +
                         [('head.' + k, v) for k, v in head.state_dict().items()]
                         if k.endswith(('.A', '.B')) or k.startswith('head.')}

    def logits(split):
        enc.eval(), head.eval()
        out = []
        with torch.no_grad(), amp():
            for x, _ in eval_dl[split]:
                out.append(head(enc(x.to(device))).float().cpu())
        return torch.cat(out)

    yva = torch.tensor([c for _, c in fold['val']])
    best, best_state, wait = np.inf, None, 0
    for epoch in range(LORA['max_epochs']):
        enc.train(), head.train()
        opt.zero_grad(set_to_none=True)
        for i, (x, yb) in enumerate(train_dl):
            with amp():
                loss = train_loss(head(enc(x.to(device))), yb.to(device)) / LORA['accumulate']
            scaler.scale(loss).backward()
            if (i + 1) % LORA['accumulate'] == 0 or i + 1 == len(train_dl):
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
        vl = val_loss(logits('val').to(device), yva.to(device)).item()
        if vl < best - 1e-4:
            best, wait, best_state = vl, 0, trainable()
        else:
            wait += 1
            if wait >= LORA['patience']:
                break
    enc.load_state_dict({k: v for k, v in best_state.items() if not k.startswith('head.')}, strict=False)
    head.load_state_dict({k[5:]: v for k, v in best_state.items() if k.startswith('head.')})
    lva, lte = logits('val').numpy(), logits('test').numpy()
    temp = fit_temperature(lva, yva.numpy())
    info = {'epochs': epoch + 1, 'best_epoch': epoch + 1 - wait, 'T': temp, 'seconds': time.time() - t0}
    del enc, head, opt
    if device == 'cuda':
        torch.cuda.empty_cache()
    return softmax(lte), softmax(lva / temp), softmax(lte / temp), info



# =============================================================================
# statistics and concepts
# =============================================================================
def corrected_ttest(a, b, ratio):
    from scipy import stats
    d = np.asarray(a) - np.asarray(b)
    var = d.var(ddof=1)
    if var == 0:
        return d.mean(), np.nan
    t = d.mean() / np.sqrt((1 / len(d) + ratio) * var)
    return d.mean(), 2 * stats.t.sf(abs(t), len(d) - 1)


def text_embeddings(name, prompts, device):
    """L2-normalised text embeddings in the image space of the backbone whose features pilot 3 saved"""
    import torch
    from transformers import AutoModel, AutoProcessor
    mid = PANEL[name][2]
    model = AutoModel.from_pretrained(mid).eval().to(device)
    proc = AutoProcessor.from_pretrained(mid)
    out = []
    with torch.no_grad():
        for i in range(0, len(prompts), 64):
            batch = [p.lower() for p in prompts[i:i + 64]]
            if CONCEPT_MODELS[name] == 'siglip':   # SigLIP was trained with 64-token padded text
                inp = proc(text=batch, padding='max_length', max_length=64, truncation=True, return_tensors='pt')
            else:
                inp = proc(text=batch, padding=True, truncation=True, return_tensors='pt')
            inp = {k: v.to(device) for k, v in inp.items() if k in ('input_ids', 'attention_mask')}
            out.append(as_tensor(model.get_text_features(**inp)).float().cpu().numpy())
    del model
    e = np.concatenate(out)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def concept_scores(name, feats, keys, device):
    """raw concept scores (images x concepts): cos(image, mean concept prompt) - cos(image, mean neutral prompt)"""
    prompts, owner = [], []
    for c, (_, syns) in CONCEPTS.items():
        for s in syns:
            for t in TEMPLATES:
                prompts.append(t.format(s))
                owner.append(c)
    prompts += NEUTRAL
    owner += ['__neutral__'] * len(NEUTRAL)
    E = text_embeddings(name, prompts, device)
    owner = np.array(owner)

    def centroid(c):
        v = E[owner == c].mean(0)
        return v / np.linalg.norm(v)
    X = np.stack([feats[k] for k in keys]).astype(np.float64)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    neutral = X @ centroid('__neutral__')
    S = np.stack([X @ centroid(c) - neutral for c in CONCEPTS], 1)
    return S - S.mean(1, keepdims=True)  # relative to the image's other concepts: removes the shared 'lesion' factor


def auc_ci(score, pos, rng):
    from sklearn.metrics import roc_auc_score
    a = roc_auc_score(pos, score)
    boot = []
    for _ in range(BOOTSTRAP):
        i = rng.integers(0, len(pos), len(pos))
        if pos[i].any() and (~pos[i]).any():
            boot.append(roc_auc_score(pos[i], score[i]))
    return a, np.percentile(boot, 2.5), np.percentile(boot, 97.5)



def paired_auc(pos, s_a, s_b, rng):
    """AUC of a and b on the same images, and the bootstrap 95% CI and two-sided p of b - a"""
    a, b = safe_auc(pos, s_a), safe_auc(pos, s_b)
    d = []
    for _ in range(BOOTSTRAP):
        i = rng.integers(0, len(pos), len(pos))
        if 0 < pos[i].sum() < len(i):
            d.append(safe_auc(pos[i], s_b[i]) - safe_auc(pos[i], s_a[i]))
    d = np.array(d)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) if len(d) else np.nan
    lo, hi = (np.percentile(d, 2.5), np.percentile(d, 97.5)) if len(d) else (np.nan, np.nan)
    return a, b, lo, hi, p



# =============================================================================
# Final: helpers
# =============================================================================
TABLES, TITLES = {}, {}


def add_table(name, df, title):
    df = df.copy()
    for c in df.columns:   # integer counts stay integers when other rows leave the cell empty
        if df[c].dtype.kind == 'f':
            v = df[c].dropna()
            if len(v) and (v == v.round()).all():
                df[c] = df[c].astype('Int64')
    df = df.astype(object).where(df.notna(), '')
    TABLES[name], TITLES[name] = df, title
    print(f'\n=== {name}: {title} ===')
    print(df.to_string(index=False))
    df.to_csv(os.path.join(OUT, f'{name}.csv'), index=False)


def ci_text(v, lo, hi, scale=100, digits=1):
    return f'{v * scale:.{digits}f} [{lo * scale:.{digits}f}, {hi * scale:.{digits}f}]'


def pooled_eval(y, p, rng, clusters=None):
    """accuracy with bootstrap CI (clusters: one cluster per distinct image / near-duplicate group, so that images
    tested in several folds are resampled together) and the usual metrics of pooled test predictions"""
    correct = p.argmax(1) == y
    lo, hi = boot_ci(lambda i: correct[i].mean(), len(y), rng, clusters)
    elo, ehi = boot_ci(lambda i: ece(p[i], y[i]), len(y), rng, clusters)
    m, b = metrics(y, p), binary(y, p)
    return correct, {'acc pooled [95% CI]': ci_text(correct.mean(), lo, hi),
                     'bal_acc': f'{m["balanced_accuracy"] * 100:.2f}', 'f1': f'{m["f1_macro"] * 100:.2f}',
                     'mcc': f'{m["mcc"] * 100:.2f}', 'auc macro': f'{m["auc_macro_ovr"]:.3f}',
                     'ece [95% CI]': ci_text(m['ece'], elo, ehi),
                     'mpox sens/spec': f'{b["sensitivity"] * 100:.1f}/{b["specificity"] * 100:.1f}',
                     'mpox AUC': f'{b["auc"]:.3f}'}


def short(lab):
    return lab.split(' (')[0]


# =============================================================================
# Final: main
# =============================================================================
def main():
    ensure_packages()
    import torch
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                                 precision_recall_fscore_support, roc_auc_score)
    from sklearn.preprocessing import StandardScaler
    os.makedirs(OUT, exist_ok=True)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 40)
    pd.set_option('display.max_rows', 400)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'device: {device}')
    T0 = time.time()
    rng = np.random.default_rng(0)

    # =========================================================================
    # S1 data (R1: duplicate screening)
    # =========================================================================
    print('\n##### S1 data #####')
    folds_dir = FOLDS_DIR or find_dir(FOLD_RE, exclude_aug=True)
    folds = discover_folds(folds_dir)
    path_all, label_all = {}, {}
    for f in folds:
        for s_ in ('train', 'val', 'test'):
            for p, c in f[s_]:
                path_all.setdefault(md5(p), p)
                label_all[md5(p)] = c
    keys_all = sorted(path_all)
    print(f'  {len(keys_all)} distinct MSLD files (MD5) before screening')
    emb = {}
    for n in EMB_REPORT:
        fe = get_features(n, [path_all[k] for k in keys_all], device)
        if fe is not None:
            emb[n] = fe
    sim = Similarity(path_all, emb)
    add_table('S1b_duplicate_sensitivity', duplicate_sensitivity(folds, sim),
              'R1: images flagged as copies before screening, by criterion and threshold (sum over the 5 folds; '
              'validation vs training, test vs training + validation)')
    folds = [screen(f, sim) for f in folds]
    fold_names = [f['name'] for f in folds]
    label_of = {md5(p): c for f in folds for s_ in ('train', 'val', 'test') for p, c in f[s_]}
    path_of = {k: path_all[k] for k in label_of}
    originals = [path_of[k] for k in sorted(path_of)]
    keys = sorted(label_of)
    labels = np.array([label_of[k] for k in keys])
    row = {k: i for i, k in enumerate(keys)}

    # near-duplicate graph of all MSLD files: groups for the grouped inner CV and the clustered bootstrap
    H = sim.ham(keys_all, keys_all)
    Cd = sim.cos(keys_all, keys_all)
    near_all = (H <= NEAR_THRESHOLD) | (Cd >= EMB_THRESHOLD)
    np.fill_diagonal(near_all, True)
    GROUP.update({k: f'g{g}' for k, g in union_groups(keys_all, near_all).items()})
    iu = np.triu_indices(len(keys_all), 1)
    Cs = sim.cos(keys_all, keys_all, 'siglip2_so400m') if 'siglip2_so400m' in emb else None
    pos_all_ = {k: i for i, k in enumerate(keys_all)}
    lab_all = np.array([label_all[k] for k in keys_all])
    pair_rows = []
    for i, j in zip(*iu):
        if H[i, j] <= 20 or Cd[i, j] >= 0.85:
            pair_rows.append({'md5 a': keys_all[i], 'md5 b': keys_all[j], 'class a': CLASSES[lab_all[i]],
                              'class b': CLASSES[lab_all[j]], 'aHash distance (dihedral)': int(H[i, j]),
                              f'cosine {EMB_MODEL}': round(float(Cd[i, j]), 4),
                              **({'cosine siglip2_so400m': round(float(Cs[i, j]), 4)} if Cs is not None else {}),
                              'near duplicate (chosen rule)': bool(near_all[i, j])})
    PR = pd.DataFrame(pair_rows)
    PR.to_csv(os.path.join(OUT, 'duplicate_pairs_msld.csv'), index=False)
    sheet = []
    if len(PR):
        for lo_, hi_ in [(0.85, 0.90), (0.90, 0.93), (0.93, 0.95), (0.95, 0.97), (0.97, 1.01)]:
            band = PR[(PR[f'cosine {EMB_MODEL}'] >= lo_) & (PR[f'cosine {EMB_MODEL}'] < hi_)]
            for _, q in band.sample(min(6, len(band)), random_state=1).iterrows():
                sheet.append((path_all[q['md5 a']], path_all[q['md5 b']],
                              f'cos {q[f"cosine {EMB_MODEL}"]:.3f}, aHash {q["aHash distance (dihedral)"]}, '
                              f'{q["class a"]}/{q["class b"]}'))
        band = PR[PR['near duplicate (chosen rule)'] & (PR[f'cosine {EMB_MODEL}'] < 0.85)]
        for _, q in band.sample(min(6, len(band)), random_state=1).iterrows():
            sheet.append((path_all[q['md5 a']], path_all[q['md5 b']],
                          f'aHash {q["aHash distance (dihedral)"]}, cos {q[f"cosine {EMB_MODEL}"]:.3f} (hash only)'))
        band = PR[(PR['aHash distance (dihedral)'].between(NEAR_THRESHOLD + 1, 16)) &
                  (PR[f'cosine {EMB_MODEL}'] < EMB_THRESHOLD)]
        for _, q in band.sample(min(6, len(band)), random_state=1).iterrows():
            sheet.append((path_all[q['md5 a']], path_all[q['md5 b']],
                          f'aHash {q["aHash distance (dihedral)"]}, cos {q[f"cosine {EMB_MODEL}"]:.3f} (hash border)'))
    pair_sheet(sheet, 'fig_duplicate_pairs_by_similarity.png',
               f'MSLD image pairs by {EMB_MODEL} cosine band (6 random pairs per band) and aHash border cases')
    t = []
    for f in folds:
        r = f['report']
        tr = [md5(p) for p, _ in f['train']]
        it = [pos_all_[k] for k in tr]
        sub = near_all[np.ix_(it, it)]
        npairs = int(np.triu(sub, 1).sum())
        gsize = pd.Series([GROUP[k] for k in tr]).value_counts()
        t.append({'fold': f['name'], **{f'n {s_}': r[f'n_{s_}'] for s_ in ('train', 'val', 'test')},
                  'val removed (exact/aHash/embedding only)':
                      f'{r["val_exact_removed"]}/{r["val_hash_removed"]}/{r["val_emb_only_removed"]}',
                  'test removed (exact/aHash/embedding only)':
                      f'{r["test_exact_removed"]}/{r["test_hash_removed"]}/{r["test_emb_only_removed"]}',
                  'near-duplicate pairs within training split': npairs,
                  'training images in a group of >= 2': int(gsize[gsize >= 2].sum()),
                  **{f'test {c}': int(sum(1 for _, yy in f['test'] if yy == i)) for i, c in enumerate(CLASSES)}})
    add_table('S1_folds', pd.DataFrame(t),
              f'official folds after duplicate screening ({len(keys)} unique originals); copy = same MD5, dihedral '
              f'aHash distance <= {NEAR_THRESHOLD} or {EMB_MODEL} cosine >= {EMB_THRESHOLD}; test screened against '
              'training + validation. Training-split near-duplicates are kept but grouped in the inner CV')
    gs = pd.Series(GROUP).value_counts()
    cross = sum(1 for i, j in zip(*iu) if near_all[i, j] and lab_all[i] != lab_all[j])
    add_table('S1c_duplicate_groups', pd.DataFrame([{
        'distinct files': len(keys_all), 'near-duplicate groups': len(gs), 'groups of >= 2': int((gs >= 2).sum()),
        'files in groups of >= 2': int(gs[gs >= 2].sum()), 'largest group': int(gs.max()),
        'near-duplicate pairs': int(np.triu(near_all, 1).sum()), 'pairs with different class labels': cross}]),
        'R1: near-duplicate groups of all MSLD files (connected components of the chosen rule)')

    # =========================================================================
    # S2 benchmark
    # =========================================================================
    print('\n##### S2 benchmark: features #####')
    needed = list(dict.fromkeys(b for bs in CONFIGS.values() for b in bs))
    feats = {n: f for n in needed if (f := get_features(n, originals, device)) is not None}
    configs = {c: bs for c, bs in CONFIGS.items() if all(b in feats for b in bs)}
    skipped = [c for c in CONFIGS if c not in configs]
    if skipped:
        print(f'  configurations without features (skipped): {skipped}')
    Xof = lambda bs, ks, src=None: np.concatenate([np.stack([(src or feats)[n][k] for k in ks]) for n in bs], 1)

    print('\n##### S2 benchmark: probes #####')
    preds, t0 = {}, time.time()
    fold_keys = {f['name']: {s_: [md5(p) for p, _ in f[s_]] for s_ in ('train', 'val', 'test')} for f in folds}
    for f in folds:
        ks = fold_keys[f['name']]
        yv = {s_: labels[[row[k] for k in ks[s_]]] for s_ in ks}
        for c, bs in configs.items():
            raw, cva, cte, info = probe_clean(Xof(bs, ks['train']), yv['train'], Xof(bs, ks['val']),
                                              Xof(bs, ks['test']), groups=groups_of(ks['train']))
            preds[c, f['name']] = dict(test_raw=raw, val=cva, test=cte, y_val=yv['val'], y_test=yv['test'],
                                       keys=ks['test'], **info)
        print(f'  {f["name"]} done ({time.time() - t0:.0f}s)', flush=True)
    if RUN_LORA:
        print('\n##### S2 benchmark: LoRA #####')
        for n in LORA_BACKBONES:
            for f in folds:
                try:
                    runs = [train_lora(n, f, s_, device) for s_ in LORA_SEEDS]
                except Exception as e:
                    print(f'  LoRA {n} {f["name"]} FAILED: {type(e).__name__}: {str(e)[:200]}')
                    break
                raw, cva, cte = (np.mean([r[i] for r in runs], 0) for i in range(3))
                ks = fold_keys[f['name']]
                preds[f'LoRA {n}', f['name']] = dict(test_raw=raw, val=cva, test=cte,
                                                     y_val=labels[[row[k] for k in ks['val']]],
                                                     y_test=labels[[row[k] for k in ks['test']]], keys=ks['test'],
                                                     **runs[0][3])
                print(f'  LoRA {n} {f["name"]}: {runs[0][3]["seconds"]:.0f}s', flush=True)
    all_configs = [c for c in dict.fromkeys(c for c, _ in preds) if all((c, f) in preds for f in fold_names)]
    pool = lambda c, k: np.concatenate([preds[c, f][k] for f in fold_names])
    y = pool(MAIN, 'y_test')
    key_test = [k for f in fold_names for k in preds[MAIN, f]['keys']]
    cl_test = groups_of(key_test)
    ratio = np.mean([len(fold_keys[f]['test']) / len(fold_keys[f]['train']) for f in fold_names])
    acc_f = lambda c: np.array([(preds[c, f]['test'].argmax(1) == preds[c, f]['y_test']).mean() for f in fold_names])
    main_correct = pool(MAIN, 'test').argmax(1) == y
    from scipy import stats as sst
    tq = sst.t.ppf(0.975, len(fold_names) - 1) + sst.t.ppf(0.80, len(fold_names) - 1)
    t = []
    for c in all_configs:
        P = pool(c, 'test')
        correct, r = pooled_eval(y, P, rng, cl_test)
        d, pt = corrected_ttest(acc_f(c), acc_f(MAIN), ratio)
        sd = (acc_f(c) - acc_f(MAIN)).std(ddof=1)
        t.append({'config': c, 'group': PANEL[configs[c][0]][0] if c in configs and len(configs[c]) == 1 else
                  ('fusion' if c in configs else 'LoRA'),
                  'acc folds mean ± SD': f'{acc_f(c).mean() * 100:.2f} ± {acc_f(c).std(ddof=1) * 100:.2f}', **r,
                  'ece raw': f'{ece(pool(c, "test_raw"), y) * 100:.1f}',
                  'detectable diff. at 80% power (pp)': '' if c == MAIN else
                  f'{tq * np.sqrt((1 / len(fold_names) + ratio) * sd ** 2) * 100:.1f}',
                  '_main': c == MAIN, '_t': np.nan if c == MAIN else pt,
                  '_m': np.nan if c == MAIN else mcnemar(correct, main_correct)})
    t = pd.DataFrame(t)
    for col in ('_t', '_m'):
        ok = t[col].notna()
        t.loc[ok, col + 'h'] = holm(t.loc[ok, col])
    fmt = lambda mn, p, h: '(main)' if mn else ('identical folds' if pd.isna(p) else f'{p:.3g} (Holm {h:.3g})')
    t['corrected t-test vs main'] = [fmt(mn, p, h) for mn, p, h in zip(t['_main'], t['_t'], t['_th'])]
    t['McNemar vs main'] = [fmt(mn, p, h) for mn, p, h in zip(t['_main'], t['_m'], t['_mh'])]
    add_table('S2_benchmark', t.drop(columns=['_main', '_t', '_m', '_th', '_mh']),
              'MSLD, 5 official folds: per-fold accuracy mean ± SD and pooled test predictions (95% CI: bootstrap '
              'clustered by near-duplicate group); corrected resampled t-test (Nadeau-Bengio) and McNemar against the '
              'main model, Holm-adjusted; smallest accuracy difference the corrected t-test detects with 80% power')

    # R2: configuration selection nested inside the training data of each fold
    lp = [c for c in configs if 'inner' in preds[c, fold_names[0]]]
    t, nested = [], []
    for f in fold_names:
        order = sorted(lp, key=lambda c: -preds[c, f]['inner'])
        best = order[0]
        acc = lambda c: (preds[c, f]['test'].argmax(1) == preds[c, f]['y_test']).mean() * 100
        t.append({'fold': f, 'selected config (highest inner OOF balanced accuracy)': best,
                  'inner bal_acc selected': f'{preds[best, f]["inner"] * 100:.2f}',
                  'inner bal_acc main': f'{preds[MAIN, f]["inner"] * 100:.2f}',
                  'rank of main': order.index(MAIN) + 1, 'runner-up': order[1],
                  'test acc selected': f'{acc(best):.2f}', 'test acc main': f'{acc(MAIN):.2f}'})
        nested.append(preds[best, f]['test'])
    Pn = np.concatenate(nested)
    _, rn = pooled_eval(y, Pn, rng, cl_test)
    _, rm = pooled_eval(y, pool(MAIN, 'test'), rng, cl_test)
    t.append({'fold': 'pooled', 'selected config (highest inner OOF balanced accuracy)': 'nested selection',
              'test acc selected': rn['acc pooled [95% CI]'], 'test acc main': rm['acc pooled [95% CI]']})
    add_table('S2b_nested_selection', pd.DataFrame(t),
              'R2: configuration chosen inside each fold by the inner out-of-fold balanced accuracy of the training '
              'split (linear-probe configurations); the test split is used only for the final estimate')

    # R3: repeated test images
    cnt = pd.Series(key_test).value_counts()
    rec = pd.DataFrame([{'test predictions': len(key_test), 'distinct test images (MD5)': len(cnt),
                         'distinct near-duplicate groups': len(set(cl_test)),
                         **{f'images tested {k}x': int((cnt == k).sum()) for k in sorted(cnt.unique())},
                         'predictions of repeated images': int(cnt[cnt > 1].sum())}])
    add_table('S2c_repeated_test_images', rec, 'R3: test images that recur across the official folds')
    uk = list(cnt.index)
    idx_of = {k: np.nonzero(np.array(key_test) == k)[0] for k in uk}
    y_img = np.array([y[idx_of[k][0]] for k in uk])
    per_img = lambda P: np.stack([P[idx_of[k]].mean(0) for k in uk])
    main_img = per_img(pool(MAIN, 'test')).argmax(1) == y_img
    t = []
    for c in all_configs:
        if c == MAIN:
            continue
        P = pool(c, 'test')
        corr = P.argmax(1) == y
        ci_ = per_img(P).argmax(1) == y_img
        d, lo, hi, pb = boot_diff(lambda i: main_correct[i].mean(), lambda i: corr[i].mean(), len(y), rng, cl_test)
        t.append({'config': c, 'acc per distinct image (averaged probabilities)': f'{ci_.mean() * 100:.1f}',
                  'acc - main, cluster bootstrap [95% CI]': f'{d * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]',
                  '_pb': pb, '_pm': mcnemar(ci_, main_img)})
    t = pd.DataFrame(t)
    t['cluster bootstrap p (Holm)'] = [f'{p:.3g} ({h:.3g})' for p, h in zip(t['_pb'], holm(t['_pb']))]
    t['McNemar per distinct image p (Holm)'] = [f'{p:.3g} ({h:.3g})' for p, h in zip(t['_pm'], holm(t['_pm']))]
    add_table('S2d_tests_repeated_images', t.drop(columns=['_pb', '_pm']),
              f'R3: comparison with the main model ({MAIN}, per-image accuracy {main_img.mean() * 100:.1f}%) that '
              'accounts for repeated test images')
    rows_out = []
    for (c, f), d in preds.items():
        for k, yt, p in zip(d['keys'], d['y_test'], d['test']):
            rows_out.append({'config': c, 'fold': f, 'md5': k, 'group': GROUP.get(k, k), 'y': CLASSES[yt],
                             **{f'p {cl}': v for cl, v in zip(CLASSES, p)}})
    pd.DataFrame(rows_out).to_csv(os.path.join(OUT, 'predictions_msld_cv.csv'), index=False)

    # =========================================================================
    # S3 reliability of the main model
    # =========================================================================
    print('\n##### S3 reliability #####')
    P = pool(MAIN, 'test')
    cm = confusion_matrix(y, P.argmax(1), labels=range(len(CLASSES)))
    pr, rc, f1, sup = precision_recall_fscore_support(y, P.argmax(1), labels=range(len(CLASSES)), zero_division=0)
    t = pd.DataFrame(cm, columns=[f'pred {c}' for c in CLASSES])
    t.insert(0, 'true class', CLASSES)
    t['n'], t['recall %'], t['precision %'], t['f1 %'] = sup, (rc * 100).round(1), (pr * 100).round(1), \
        (f1 * 100).round(1)
    add_table('S3a_confusion_main', t, f'confusion matrix of {MAIN}, pooled test predictions')
    t = []
    for c in CONFORMAL_CONFIGS:
        if (c, fold_names[0]) not in preds:
            continue
        Pc = pool(c, 'test')
        flags = np.concatenate([preds[c, f]['test'][:, MPOX] >= threshold_for_sensitivity(
            preds[c, f]['y_val'], preds[c, f]['val'], SENS_TARGET) for f in fold_names])
        Pt = Pc.copy()
        Pt[:, MPOX] = flags.astype(float)
        for lab, b_ in (('argmax', binary(y, Pc)),
                        (f'threshold for {SENS_TARGET:.0%} sensitivity on validation', binary(y, Pt, 0.5))):
            t.append({'config': c, 'operating point': lab, **{k: f'{v * 100:.1f}' for k, v in b_.items() if k != 'auc'},
                      'mpox AUC': f'{binary(y, Pc)["auc"]:.3f}'})
    add_table('S3b_mpox_screening', pd.DataFrame(t), 'mpox vs rest, pooled test predictions')
    t = []
    for c in CONFORMAL_CONFIGS:
        if (c, fold_names[0]) in preds:
            s_ = selective(pool(c, 'test'), y)
            t.append({'config': c, **{k: f'{v * 100:.1f}' if k != 'AURC' else f'{v:.4f}' for k, v in s_.items()}})
    add_table('S3c_selective', pd.DataFrame(t), 'selective prediction: accuracy (%) after referring the least '
                                                 'confident cases to a clinician')
    t = []
    for c in CONFORMAL_CONFIGS:
        if (c, fold_names[0]) not in preds:
            continue
        for alpha in ALPHAS:
            for mondrian in (False, True):
                S = np.concatenate([lac_sets(preds[c, f]['val'], preds[c, f]['y_val'], preds[c, f]['test'], alpha,
                                             mondrian) for f in fold_names])
                cover, size = S[np.arange(len(y)), y], S.sum(1)
                per = [cover[y == k].mean() for k in range(len(CLASSES))]
                t.append({'config': c, 'target': f'{int(round((1 - alpha) * 100))}%',
                          'method': 'class-conditional' if mondrian else 'marginal',
                          'coverage': f'{cover.mean() * 100:.1f}', 'mpox coverage': f'{per[MPOX] * 100:.1f}',
                          'min class coverage': f'{min(per) * 100:.1f} ({CLASSES[int(np.argmin(per))]})',
                          'mean set size': f'{size.mean():.2f}', 'singletons %': f'{(size == 1).mean() * 100:.0f}'})
    add_table('S3d_conformal', pd.DataFrame(t), 'split conformal prediction (LAC), calibrated on the validation split '
                                                'of each fold')

    # =========================================================================
    # S4 concepts
    # =========================================================================
    print('\n##### S4 concepts #####')
    names = list(CONCEPTS)
    Zs = {}
    for n in CONCEPT_MODELS:
        raw = concept_scores(n, feats[n], keys, device)
        Zs[n] = (raw - raw.mean(0)) / raw.std(0)
        if device == 'cuda':
            torch.cuda.empty_cache()
    models = list(CONCEPT_MODELS)
    Z = np.mean([Zs[n] for n in models], 0)
    t = []
    for j, c in enumerate(names):
        aucs = [roc_auc_score(labels == i, Z[:, j]) for i in range(len(CLASSES))]
        t.append({'concept': c, 'group': CONCEPTS[c][0],
                  'rho monet~siglip2': f'{spearmanr(Zs[models[0]][:, j], Zs[models[1]][:, j])[0]:.2f}',
                  **{k: f'{Z[labels == i, j].mean():+.2f}' for i, k in enumerate(CLASSES)},
                  'highest in (one-vs-rest AUC)': f'{CLASSES[int(np.argmax(aucs))]} ({max(aucs):.2f})'})
    add_table('S4a_concept_profiles', pd.DataFrame(t), 'mean concept score (z, consensus of MONET and SigLIP2) per '
                                                       'class, all MSLD originals')
    a, b = CLASSES.index(PAIR[0]), CLASSES.index(PAIR[1])
    sel = np.isin(labels, [a, b])
    pos = labels[sel] == b
    t = []
    for j, c in enumerate(names):
        auc, lo, hi = auc_ci(Z[sel, j], pos, rng)
        sd = np.sqrt((Z[sel][pos, j].var(ddof=1) + Z[sel][~pos, j].var(ddof=1)) / 2)
        t.append({'concept': c, 'group': CONCEPTS[c][0], 'AUC': auc, 'AUC [95% CI]': f'{auc:.3f} [{lo:.3f}, {hi:.3f}]',
                  f'z {PAIR[0]}': f'{Z[labels == a, j].mean():+.2f}', f'z {PAIR[1]}': f'{Z[labels == b, j].mean():+.2f}',
                  "Cohen's d": f'{(Z[sel][pos, j].mean() - Z[sel][~pos, j].mean()) / sd:+.2f}',
                  **{f'AUC {n}': f'{roc_auc_score(pos, Zs[n][sel, j]):.3f}' for n in models}})
    pair_tab = pd.DataFrame(t)
    pair_tab = pair_tab.reindex((pair_tab['AUC'] - 0.5).abs().sort_values(ascending=False).index)
    add_table('S4b_concepts_mpox_vs_chickenpox', pair_tab.drop(columns='AUC'),
              f'{PAIR[1]} vs {PAIR[0]}: concept AUC (> 0.5 = higher in {PAIR[1]}), sorted by separation')
    C_all = np.concatenate([Zs[n] for n in models], 1)
    cp = {k: [] for k in ('CBM (concepts only)', 'main + concepts', 'two-stage')}
    for f in fold_names:
        ks = fold_keys[f]
        yy = {s_: labels[[row[k] for k in ks[s_]]] for s_ in ks}
        g_tr = groups_of(ks['train'])
        Xm = {s_: Xof(CONFIGS[MAIN], ks[s_]) for s_ in ks}
        Xc = {s_: C_all[[row[k] for k in ks[s_]]] for s_ in ks}
        cp['CBM (concepts only)'].append(probe_clean(Xc['train'], yy['train'], Xc['val'], Xc['test'], g_tr)[2])
        Xmc = {s_: np.concatenate([Xm[s_], Xc[s_]], 1) for s_ in ks}
        cp['main + concepts'].append(probe_clean(Xmc['train'], yy['train'], Xmc['val'], Xmc['test'], g_tr)[2])
        main_te = preds[MAIN, f]['test']
        tr = np.isin(yy['train'], [a, b])
        pair_te = probe_clean(Xm['train'][tr], yy['train'][tr], Xm['val'], Xm['test'],
                              None if g_tr is None else g_tr[tr])[2]
        two = main_te.copy()
        route = np.isin(main_te.argmax(1), [a, b])
        mass = main_te[route][:, [a, b]].sum(1)
        share = pair_te[route][:, [a, b]] / pair_te[route][:, [a, b]].sum(1, keepdims=True)
        two[np.ix_(route, [a, b])] = share * mass[:, None]
        cp['two-stage'].append(two)
    t = []
    for k, p in [('main', pool(MAIN, 'test'))] + [(k, np.concatenate(v)) for k, v in cp.items()]:
        correct, r = pooled_eval(y, p, rng, cl_test)
        pred = p.argmax(1)
        t.append({'model': k, 'acc pooled [95% CI]': r['acc pooled [95% CI]'], 'bal_acc': r['bal_acc'],
                  f'{PAIR[0]} recall': f'{(pred[y == a] == a).mean() * 100:.1f}',
                  f'{PAIR[1]} recall': f'{(pred[y == b] == b).mean() * 100:.1f}',
                  f'{PAIR[0]}<->{PAIR[1]} errors': int(((pred == a) & (y == b)).sum() + ((pred == b) & (y == a)).sum()),
                  'McNemar vs main': '(main)' if k == 'main' else f'p={mcnemar(correct, main_correct):.3g}'})
    add_table('S4c_concept_models', pd.DataFrame(t), 'concept-bottleneck and two-stage models, pooled test predictions')
    pred = pool(MAIN, 'test').argmax(1)
    zt = Z[[row[k] for k in key_test]]
    grp_out = {f'{PAIR[0]} correct': (y == a) & (pred == a), f'{PAIR[0]} -> {PAIR[1]}': (y == a) & (pred == b),
               f'{PAIR[1]} -> {PAIR[0]}': (y == b) & (pred == a), f'{PAIR[1]} correct': (y == b) & (pred == b)}
    top = pair_tab['concept'].head(10).tolist()
    t = pd.DataFrame({g: [f'{zt[m, names.index(c)].mean():+.2f}' if m.any() else '' for c in top]
                      for g, m in grp_out.items()}, index=top)
    t.loc['n images'] = [str(int(m.sum())) for m in grp_out.values()]
    add_table('S4d_concept_error_profiles', t.reset_index().rename(columns={'index': 'concept'}),
              f'mean concept z of the main model\'s {PAIR[0]}/{PAIR[1]} test images by outcome')
    pd.DataFrame(Z, columns=names).assign(md5=keys, label=[CLASSES[i] for i in labels]).to_csv(
        os.path.join(OUT, 'concept_scores_msld.csv'), index=False)

    # =========================================================================
    # S5 shortcut audit (R4: fixed-model masking with area-matched random masks)
    # =========================================================================
    print('\n##### S5 shortcut audit #####')
    A = pd.DataFrame([attributes(path_of[k]) for k in keys])
    grp_msld = np.array([ita_group(v) for v in A['ITA']])
    t = []
    for col in ATTRS:
        v = A[col].to_numpy(float)
        ok = sel & np.isfinite(v)
        pz, s_ = labels[ok] == b, v[ok]
        auc = safe_auc(pz, s_)
        lo, hi = boot_ci(lambda i: safe_auc(pz[i], s_[i]), len(s_), rng)
        t.append({'attribute': col, **{c: f'{np.nanmedian(v[labels == i]):.3g}' for i, c in enumerate(CLASSES)},
                  'Mpox vs Chickenpox AUC [95% CI]': f'{auc:.3f} [{lo:.3f}, {hi:.3f}]', '_s': abs(auc - 0.5)})
    t = pd.DataFrame(t).sort_values('_s', ascending=False).drop(columns='_s')
    add_table('S5a_image_attributes', t, 'median image attribute per class (MSLD originals) and Mpox vs Chickenpox '
                                         'AUC (> 0.5 = higher in Mpox)')
    MVAR = MASKS + RANDOM_MASKS
    area = {v: np.mean([mask_of(np.array(Image.open(path_of[k]).convert('RGB')), v,
                                seed=int(md5(path_of[k])[:8], 16)).mean() for k in keys]) for v in MVAR}
    mask_items = {v: [(k, (lambda p=path_of[k], v=v: masked(p, v))) for k in keys] for v in MVAR}
    mfeats = {n: features_for(n, mask_items, device) for n in CONFIGS[MAIN]}
    X_attr = A[ATTRS].to_numpy(float)
    attr_sets = {'image attributes (all 14)': ATTRS, 'file attributes (size, format, JPEG)': FILE_ATTRS,
                 'pixel attributes (colour, skin tone, sharpness)': PIXEL_ATTRS}
    sp = {**{f'fixed model, {v}': [] for v in MVAR}, **{f'retrained, {v}': [] for v in MVAR},
          **{k: [] for k in attr_sets}}
    for f in fold_names:
        ks = fold_keys[f]
        yy = {s_: labels[[row[k] for k in ks[s_]]] for s_ in ks}
        src = {v: {n: mfeats[n][v] for n in CONFIGS[MAIN]} for v in MVAR}
        outs, _ = probe7(Xof(CONFIGS[MAIN], ks['train']), yy['train'],
                         [Xof(CONFIGS[MAIN], ks['test'], src[v]) for v in MVAR], groups=groups_of(ks['train']))
        for v, p in zip(MVAR, outs):
            sp[f'fixed model, {v}'].append(p)
            sp[f'retrained, {v}'].append(probe_clean(Xof(CONFIGS[MAIN], ks['train'], src[v]), yy['train'],
                                                     Xof(CONFIGS[MAIN], ks['val'], src[v]),
                                                     Xof(CONFIGS[MAIN], ks['test'], src[v]),
                                                     groups_of(ks['train']))[2])
        itr, ite = [row[k] for k in ks['train']], [row[k] for k in ks['test']]
        for k, cols in attr_sets.items():
            j = [ATTRS.index(c) for c in cols]
            sp[k].append(attr_probs(X_attr[itr][:, j], yy['train'], X_attr[ite][:, j]))
    t = []
    P0 = pool(MAIN, 'test')
    for k, p in [(MAIN, P0)] + [(k, np.concatenate(v)) for k, v in sp.items()]:
        r, correct = evaluate(y, p, rng, clusters=cl_test)
        v = k.split(', ', 1)[-1]
        t.append({'model': k, 'grey-filled area %': f'{area[v] * 100:.0f}' if v in area else '', **r,
                  'predictions changed vs original %': f'{(p.argmax(1) != P0.argmax(1)).mean() * 100:.1f}'
                  if k.startswith('fixed') else '',
                  'McNemar vs main': '(main)' if k == MAIN else f'p={mcnemar(correct, main_correct):.3g}'})
    maj = np.bincount(y, minlength=len(CLASSES)).max() / len(y)
    t.append({'model': 'chance (majority class / uniform)', 'n': len(y), 'acc 6-class [95% CI]': f'{maj * 100:.1f}',
              'bal_acc 6-class': f'{100 / len(CLASSES):.1f}', 'mpox AUC [95% CI]': '0.500'})
    add_table('S5b_masks_and_attribute_models', pd.DataFrame(t),
              'R4: pooled test predictions. fixed model = probe trained on the original training images and applied to '
              'masked test images; retrained = probe trained and tested on masked images; random masks = 16 x 16 '
              'grid blocks matched to the area of the skin or background mask of each image')
    g_test = grp_msld[[row[k] for k in key_test]]
    t = []
    for _, lab in ITA_GROUPS:
        m = g_test == lab
        rec_ = lambda c: fmt_rate(int((pred[m & (y == c)] == c).sum()), int((m & (y == c)).sum()))
        t.append({'ITA group': lab, 'n': int(m.sum()), 'accuracy': f'{(pred[m] == y[m]).mean() * 100:.1f}',
                  'Mpox recall': rec_(b), 'Chickenpox recall': rec_(a),
                  **{c: int((y[m] == i).sum()) for i, c in enumerate(CLASSES)}})
    add_table('S5c_msld_by_skin_tone', pd.DataFrame(t), 'main model by skin-tone group (ITA), pooled test images; '
                                                        'rate [95% Wilson CI] (k/n)')
    IV = pd.DataFrame([ita_variants(path_of[k]) for k in keys])
    A.assign(md5=keys, label=[CLASSES[i] for i in labels], tone_group=grp_msld,
             **{c: IV[c].to_numpy() for c in IV}).to_csv(os.path.join(OUT, 'attributes_msld.csv'), index=False)

    # =========================================================================
    # S6 external validation
    # =========================================================================
    print('\n##### S6 external validation #####')
    ext = external_datasets(folds_dir)
    rows = []
    for name, items in ext.items():
        seen = set()
        for p, yv, c in items:
            h = md5(p)
            if h not in seen:
                seen.add(h)
                rows.append({'dataset': name, 'path': p, 'md5': h, 'y': yv, 'class': c, 'exact': h in path_all})
        print(f'  {name}: {len(items)} images, {len(seen)} unique, classes {sorted({c for _, _, c in items})}')
    E = pd.DataFrame(rows, columns=['dataset', 'path', 'md5', 'y', 'class', 'exact'])
    if E.empty:
        raise SystemExit('no external dataset found: check EXTERNAL_DIRS and the inputs of the notebook')
    ext_keys = list(dict.fromkeys(E['md5']))
    ext_path = dict(zip(E['md5'], E['path']))
    eemb = {}
    for n in emb:
        got = features_for(n, {'external original': [(h, (lambda p=ext_path[h]: variant(p, 'original')))
                                                     for h in ext_keys]}, device)
        if 'external original' in got:
            eemb[n] = got['external original']
    sim_x = Similarity({**path_all, **ext_path}, {n: {**emb[n], **eemb[n]} for n in eemb})
    ek = list(E['md5'])
    E['aHash distance to MSLD'] = sim_x.ham(ek, keys_all).min(1)
    E['cosine to MSLD'] = sim_x.cos(ek, keys_all).max(1) if EMB_MODEL in eemb else np.nan
    E['near'] = ~E['exact'] & (E['aHash distance to MSLD'] <= NEAR_THRESHOLD)
    E['embedding near'] = ~E['exact'] & ~E['near'] & (E['cosine to MSLD'] >= EMB_THRESHOLD)
    E['independent'] = ~E['exact'] & ~E['near'] & ~E['embedding near']
    shipped, shipped_ita = tone_labels(list(E['path']))
    base_name = E['path'].map(lambda p: os.path.basename(p).lower())
    E['tone label'] = base_name.map(lambda v: shipped.get(v, ''))
    E['ITA authors'] = base_name.map(lambda v: shipped_ita.get(v, np.nan))
    AE = pd.DataFrame([attributes(p) for p in E['path']], columns=ATTRS)
    E['ITA'] = AE['ITA'].to_numpy()
    E['tone group'] = E['ITA'].map(ita_group)
    E['skin fraction'] = AE['skin fraction'].to_numpy()
    IVE = pd.DataFrame([ita_variants(p) for p in E['path']])
    for c in IVE:
        E[c] = IVE[c].to_numpy()
        E[f'{c} group'] = E[c].map(ita_group)
    t = []
    for (name, c), g in E.groupby(['dataset', 'class'], sort=False):
        t.append({'dataset': name, 'class': c, 'in MSLD classes': 'yes' if g['y'].iloc[0] >= 0 else 'no',
                  'unique images': len(g), 'exact copies of MSLD': int(g['exact'].sum()),
                  'near copies (aHash)': int(g['near'].sum()), 'near copies (embedding only)':
                  int(g['embedding near'].sum()), 'independent': int(g['independent'].sum()),
                  **{f'independent {short(lab)}': int((g['independent'] & (g['tone group'] == lab)).sum())
                     for _, lab in ITA_GROUPS}})
    add_table('S6a_external_data', pd.DataFrame(t), 'external images: copies of the MSLD files (removed from the '
                                                    'test) and skin-tone groups of the independent images')
    ok = E['ITA authors'].notna() & E['ITA'].notna()
    if ok.sum() >= 10:
        o = E[ok]
        ours = np.where(o['ITA'] > 10, 'light', 'dark')
        has = o['tone label'].isin(['light', 'dark']).to_numpy()
        add_table('S6b_ita_check', pd.DataFrame([{
            'dataset': ', '.join(sorted(set(o['dataset']))), 'images': int(ok.sum()),
            'Spearman rho': f'{spearmanr(o["ITA"], o["ITA authors"])[0]:.3f}',
            'median abs difference (deg)': f'{np.median(np.abs(o["ITA"] - o["ITA authors"])):.1f}',
            'light/dark agreement': f'{(ours[has] == o["tone label"].to_numpy()[has]).mean() * 100:.1f}%',
            'Cohen kappa': f'{cohen_kappa_score(ours[has], o["tone label"].to_numpy()[has]):.3f}'}]),
            'our ITA (YCrCb skin pixels; light = ITA > 10) against the ITA and labels of the MCSI authors')
    t = []
    for src, D in (('MSLD', A.assign(**{c: IV[c].to_numpy() for c in IV}).assign(dataset='MSLD')),
                   *[(n, E[E['dataset'] == n].reset_index(drop=True)) for n in ext]):
        for c in IVE:
            okv = D['ITA'].notna() & D[c].notna()
            g0, g1 = D['ITA'].map(ita_group)[okv], D[c].map(ita_group)[okv]
            r = {'images': src, 'variant': c, 'n with both': int(okv.sum()),
                 'median skin fraction': f'{D["skin fraction"].median():.2f}' if 'skin fraction' in D else '',
                 'Spearman rho with whole-image ITA': f'{spearmanr(D["ITA"][okv], D[c][okv])[0]:.3f}',
                 'median shift (deg)': f'{np.median(D[c][okv] - D["ITA"][okv]):+.1f}',
                 'same 3-level group %': f'{(g0 == g1).mean() * 100:.1f}',
                 'kappa (3 groups)': f'{cohen_kappa_score(g0, g1):.3f}'}
            if 'ITA authors' in D and D['ITA authors'].notna().sum() >= 10:
                oa = D[c].notna() & D['ITA authors'].notna()
                r['Spearman rho with MCSI authors\' ITA'] = f'{spearmanr(D[c][oa], D["ITA authors"][oa])[0]:.3f}'
            t.append(r)
    add_table('S6b2_ita_variants', pd.DataFrame(t),
              'R5: lesion-robust ITA variants (border ring of surrounding skin; skin pixels without the darkest and '
              'reddest quarter) against the whole-image ITA')

    # within / between the external datasets
    Ei = E[E['independent']].reset_index(drop=True)
    Ec = E[~E['independent']].reset_index(drop=True)
    yi, yc = Ei['y'].to_numpy(int), Ec['y'].to_numpy(int)
    ki = list(Ei['md5'])
    He, Ce = sim_x.ham(ki, ki), (sim_x.cos(ki, ki) if EMB_MODEL in eemb else np.zeros((len(ki), len(ki))))
    same = np.array([[x == z for z in ki] for x in ki])
    near_e = same | (He <= NEAR_THRESHOLD) | (Ce >= EMB_THRESHOLD)
    eg = union_groups(list(range(len(ki))), near_e)
    cl_ext = np.array([f'e{eg[i]}' for i in range(len(ki))])
    Ei['group'] = cl_ext
    ds = Ei['dataset'].to_numpy()
    t = []
    for d1, d2 in [(n, n) for n in ext] + ([tuple(ext)] if len(ext) == 2 else []):
        m = np.triu(near_e, 1) & (((ds[:, None] == d1) & (ds[None, :] == d2)) | ((ds[:, None] == d2) &
                                                                                  (ds[None, :] == d1)))
        ii, jj = np.nonzero(m)
        t.append({'pair of datasets': d1 if d1 == d2 else f'{d1} x {d2}', 'near-duplicate pairs': int(m.sum()),
                  'of which identical files': int(same[ii, jj].sum()),
                  'pairs with different class labels': int((Ei['class'].to_numpy()[ii] !=
                                                            Ei['class'].to_numpy()[jj]).sum())})
    gsz = pd.Series(cl_ext).value_counts()
    t.append({'pair of datasets': 'all independent images', 'near-duplicate pairs': int(np.triu(near_e, 1).sum()),
              'groups of >= 2 (used as bootstrap clusters)': int((gsz >= 2).sum()),
              'images in groups of >= 2': int(gsz[gsz >= 2].sum())})
    for thr_ in EMB_GRID:
        t.append({'pair of datasets': f'external vs MSLD, {EMB_MODEL} cosine >= {thr_}',
                  'flagged as copies of MSLD': int((E['exact'] | E['near'] | (E['cosine to MSLD'] >= thr_)).sum())})
    add_table('S6e_external_duplicates', pd.DataFrame(t),
              'R1: near-duplicates within and between the external datasets (independent images) and sensitivity of '
              'the external screening to the embedding threshold')

    # manual skin-tone rating sheet (stratified random sample of the independent external images)
    samp = []
    for (dname, g), d in Ei.groupby(['dataset', 'tone group']):
        samp.append(d.sample(min(10, len(d)), random_state=0))
    samp = pd.concat(samp).sample(frac=1, random_state=0).reset_index(drop=True)
    samp['id'] = [f'T{i + 1:02d}' for i in range(len(samp))]
    for j in range(0, len(samp), 20):
        image_sheet(list(zip(samp['id'][j:j + 20], [ext_path[h] for h in samp['md5'][j:j + 20]])),
                    f'manual_tone_sheet_{j // 20 + 1}.png')
    samp[['id']].assign(**{'rater 1 Monk scale (1-10)': '', 'rater 2 Monk scale (1-10)': '',
                           'lesion-free skin visible (y/n)': ''}).to_csv(
        os.path.join(OUT, 'manual_tone_template.csv'), index=False)
    samp[['id', 'dataset', 'md5', 'class', 'ITA', 'ITA border', 'ITA trimmed', 'tone group', 'tone label']].to_csv(
        os.path.join(OUT, 'manual_tone_key.csv'), index=False)

    # features of every image variant needed by S6 and S7
    kinds_msld = sorted({k for v, au, _ in METHODS.values() for k in [v] + au} - {'original'})
    kinds_ext = sorted(({v for v, _, _ in METHODS.values()} | set(TONE_PERTURB)) - {'original'})
    vf = {}
    for n in dict.fromkeys(bb for c in EXTERNAL_CONFIGS if c in configs for bb in configs[c]):
        sets = {'external original': [(h, (lambda p=ext_path[h]: variant(p, 'original'))) for h in ext_keys]}
        if n in CONFIGS[MAIN]:
            sets.update({f'msld {k}': [(h, (lambda p=path_of[h], k=k: variant(p, k))) for h in keys]
                         for k in kinds_msld})
            sets.update({f'external {k}': [(h, (lambda p=ext_path[h], k=k: variant(p, k))) for h in ext_keys]
                         for k in kinds_ext})
        for tag, fe in features_for(n, sets, device).items():
            src, kind = tag.split(' ', 1)
            vf[(n, src, kind)] = fe
        vf[(n, 'msld', 'original')] = feats[n]
    XV = lambda bs, src, kind, ks: np.concatenate([np.stack([vf[(n, src, kind)][k] for k in ks]) for n in bs], 1)

    subsets = [(n, (Ei['dataset'] == n).to_numpy()) for n in ext] + \
        ([('all external', np.ones(len(Ei), bool))] if len(ext) > 1 else [])
    g_all = groups_of(keys)
    PE, thr_sens = {}, {}
    for c in [c for c in EXTERNAL_CONFIGS if c in configs]:
        (pi, pc), oof = probe7(XV(configs[c], 'msld', 'original', keys), labels,
                               [XV(configs[c], 'external', 'original', ki),
                                XV(configs[c], 'external', 'original', list(Ec['md5']))], groups=g_all)
        PE[c] = (pi, pc)
        thr_sens[c] = threshold_for_sensitivity(labels, oof, SENS_TARGET)
    p_attr = attr_probs(X_attr, labels, AE.loc[E['independent'].to_numpy(), ATTRS].to_numpy(float))
    t, conf = [], []
    for name, s in subsets:
        ref = evaluate(yi[s], PE[MAIN][0][s], np.random.default_rng(0))[1]
        for c, (pi, _) in PE.items():
            r, corr = evaluate(yi[s], pi[s], rng, thr=thr_sens[c], clusters=cl_ext[s])
            t.append({'subset': name, 'model': c, **r,
                      'McNemar (6-class) vs main': '(main)' if c == MAIN else f'p={mcnemar(corr, ref):.3g}'})
        r, _ = evaluate(yi[s], p_attr[s], rng, clusters=cl_ext[s])
        t.append({'subset': name, 'model': 'image attributes (all 14)', **r})
        if name == subsets[-1][0] and len(Ec) >= 10:
            r, _ = evaluate(yc, PE[MAIN][1], rng, thr=thr_sens[MAIN])
            t.append({'subset': 'copies of MSLD (not independent)', 'model': MAIN, **r})
        pm = PE[MAIN][0][s].argmax(1)
        for cls in dict.fromkeys(Ei.loc[s, 'class']):
            m = (Ei.loc[s, 'class'] == cls).to_numpy()
            conf.append({'subset': name, 'true class': cls, 'n': int(m.sum()),
                         **{c: int((pm[m] == i).sum()) for i, c in enumerate(CLASSES)}})
    add_table('S6c_external', pd.DataFrame(t),
              'independent external images, models trained on all MSLD images (no re-training). Primary: six-class '
              'accuracy on the images of MSLD classes (k/n; 95% CI clustered by near-duplicate group); restricted = '
              'prediction limited to the classes of the dataset; mpox metrics on all images (classes outside MSLD = '
              'non-mpox); images outside the MSLD classes (acne) reported separately; threshold: 95% mpox '
              'sensitivity on MSLD out-of-fold predictions')
    add_table('S6d_external_confusion', pd.DataFrame(conf), 'main model on the independent external images')

    # =========================================================================
    # S7 skin tone (R5)
    # =========================================================================
    print('\n##### S7 skin tone #####')
    bs = CONFIGS[MAIN]
    PERT_METHODS = ['baseline', 'tone aug +-15']
    cvp = {m: [] for m in METHODS}
    cvpert = {m: {k: [] for k in TONE_PERTURB} for m in PERT_METHODS}
    for f in fold_names:
        ks = fold_keys[f]
        itr = [row[k] for k in ks['train']]
        ytr = labels[itr]
        for m, (kind, aug, rw) in METHODS.items():
            w = tone_weights(ytr, grp_msld[itr]) if rw else None
            tests = [XV(bs, 'msld', kind, ks['test'])]
            if m in PERT_METHODS:
                tests += [XV(bs, 'msld', k, ks['test']) for k in TONE_PERTURB]
            ps, _ = probe7(XV(bs, 'msld', kind, ks['train']), ytr, tests,
                           aug=[XV(bs, 'msld', au, ks['train']) for au in aug], w=w, groups=groups_of(ks['train']))
            cvp[m].append(ps[0])
            if m in PERT_METHODS:
                for k, p in zip(TONE_PERTURB, ps[1:]):
                    cvpert[m][k].append(p)
        print(f'  {f} done', flush=True)
    t = []
    for m, ps in cvp.items():
        p = np.concatenate(ps)
        pr_ = p.argmax(1)
        r = {'method': m, 'acc': f'{(pr_ == y).mean() * 100:.1f}',
             'bal_acc': f'{balanced_accuracy_score(y, pr_) * 100:.1f}',
             'mpox AUC': f'{safe_auc(y == MPOX, p[:, MPOX]):.3f}'}
        for _, lab in ITA_GROUPS:
            s = (y == MPOX) & (g_test == lab)
            r[f'mpox sens, {short(lab)}'] = fmt_rate(int((pr_[s] == MPOX).sum()), int(s.sum()))
            s2 = (y != MPOX) & (g_test == lab)
            r[f'mpox FPR, {short(lab)}'] = fmt_rate(int((pr_[s2] == MPOX).sum()), int(s2.sum()))
        t.append(r)
    add_table('S7a_tone_methods_msld_cv', pd.DataFrame(t), f'{MAIN}, MSLD pooled test predictions of the 5 folds, '
                                                           'by skin-tone method')
    w_all = tone_weights(labels, grp_msld)
    PT, OOF, PTP = {}, {}, {}
    for m, (kind, aug, rw) in METHODS.items():
        tests = [XV(bs, 'external', kind, ki)]
        if m in PERT_METHODS:
            tests += [XV(bs, 'external', k, ki) for k in TONE_PERTURB]
        ps, OOF[m] = probe7(XV(bs, 'msld', kind, keys), labels, tests, aug=[XV(bs, 'msld', au, keys) for au in aug],
                            w=w_all if rw else None, groups=g_all)
        PT[m] = ps[0]
        if m in PERT_METHODS:
            PTP[m] = dict(zip(TONE_PERTURB, ps[1:]))
    t = []
    for name, s in subsets:
        for m, p in PT.items():
            r, _ = evaluate(yi[s], p[s], rng, clusters=cl_ext[s])
            t.append({'subset': name, 'method': m, **r})
    add_table('S7b_tone_methods_external', pd.DataFrame(t),
              f'{MAIN}, independent external images, by skin-tone method (exploratory: the tone methods were added '
              'after the first external results)')

    # within-group and between-group analyses with one bootstrap per grouping x subset
    full = subsets[-1][1]
    groupings = [('ITA (ours)', Ei['tone group'].to_numpy(), [l for _, l in ITA_GROUPS])]
    for c in IVE:
        groupings.append((c, Ei[f'{c} group'].to_numpy(), [l for _, l in ITA_GROUPS]))
    if (Ei['tone label'] != '').any():
        groupings.append(('label of the MCSI authors', Ei['tone label'].to_numpy(), ['light', 'dark']))
    METRICS = ['AUC', 'AUC, negatives reweighted to the overall class mix', 'Mpox-vs-Chickenpox AUC',
               'sens (argmax)', 'FPR (argmax)', f'sens at {SPEC_TARGET:.0%} spec within group',
               f'sens at {SPEC_TARGET:.0%} spec over all non-mpox']

    def metric_fns(p, yy, grp, g, thr_common):
        pos_, s_, fl_ = yy == MPOX, p[:, MPOX], p.argmax(1) == MPOX
        negmix = pd.Series(yy[~pos_]).value_counts(normalize=True)

        def ing(i):
            return i[grp[i] == g]

        def auc_(i):
            k = ing(i)
            return safe_auc(pos_[k], s_[k])

        def auc_adj(i):
            k = ing(i)
            kp = k[pos_[k]]
            vals, ws = [], []
            for c_, wc in negmix.items():
                kn = k[yy[k] == c_]
                if len(kn) and len(kp):
                    vals.append(safe_auc(np.r_[np.ones(len(kp), bool), np.zeros(len(kn), bool)],
                                         np.r_[s_[kp], s_[kn]]))
                    ws.append(wc)
            return float(np.average(vals, weights=ws)) if vals else np.nan

        def pair_(i):
            k = ing(i)
            k = k[np.isin(yy[k], [MPOX, CHICKENPOX])]
            return safe_auc(yy[k] == MPOX, p[k, MPOX] / (p[k, MPOX] + p[k, CHICKENPOX] + 1e-12))

        def sens_(i):
            k = ing(i)
            k = k[pos_[k]]
            return fl_[k].mean() if len(k) else np.nan

        def fpr_(i):
            k = ing(i)
            k = k[~pos_[k]]
            return fl_[k].mean() if len(k) else np.nan

        def matched(i):
            k = ing(i)
            neg, pp = s_[k][~pos_[k]], s_[k][pos_[k]]
            return (pp > np.quantile(neg, SPEC_TARGET)).mean() if len(neg) and len(pp) else np.nan

        def common(i):
            k = ing(i)
            k = k[pos_[k]]
            return (s_[k] > thr_common).mean() if len(k) else np.nan
        return [auc_, auc_adj, pair_, sens_, fpr_, matched, common]

    t, tg = [], []
    for gname, grp_all, levels in groupings:
        for sname, s in subsets:
            yy, grp, cl = yi[s], grp_all[s], cl_ext[s]
            present = [g for g in levels if ((grp == g) & (yy == MPOX)).any() and ((grp == g) & (yy != MPOX)).any()]
            if len(present) < 2:
                continue
            meths = list(METHODS) if (gname == 'ITA (ours)' and sname == subsets[-1][0]) else PERT_METHODS
            fns, ix = [], {}
            for m in meths:
                p = PT[m][s]
                thr_c = np.quantile(p[yy != MPOX, MPOX], SPEC_TARGET)
                for g in present:
                    for mi, fn in enumerate(metric_fns(p, yy, grp, g, thr_c)):
                        ix[m, g, METRICS[mi]] = len(fns)
                        fns.append(fn)
            full_v, reps = boot_many(fns, len(yy), rng, cl)
            for m in meths:
                for g in present:
                    k = (grp == g)
                    r = {'skin tone from': gname, 'subset': sname, 'group': short(g), 'method': m,
                         'mpox n': int((k & (yy == MPOX)).sum()), 'non-mpox n': int((k & (yy != MPOX)).sum()),
                         'non-mpox class mix': ', '.join(f'{CLASSES[c] if c >= 0 else "outside MSLD"} {v * 100:.0f}%'
                                                         for c, v in pd.Series(yy[k & (yy != MPOX)])
                                                         .value_counts(normalize=True).items())}
                    for mt in METRICS:
                        j = ix[m, g, mt]
                        lo, hi = rep_ci(reps[:, j])
                        sc = 1 if 'AUC' in mt else 100
                        dg = 3 if 'AUC' in mt else 1
                        r[mt] = f'{full_v[j] * sc:.{dg}f} [{lo * sc:.{dg}f}, {hi * sc:.{dg}f}]'
                    if m != 'baseline':
                        j0, j1 = ix['baseline', g, 'AUC'], ix[m, g, 'AUC']
                        d = reps[:, j1] - reps[:, j0]
                        lo, hi = rep_ci(d)
                        r['AUC - baseline [95% CI]'] = f'{full_v[j1] - full_v[j0]:+.3f} [{lo:+.3f}, {hi:+.3f}]'
                        r['p'] = f'{rep_p(d):.3g}'
                    t.append(r)
                gl, gd = present[0], present[-1]   # lightest and darkest group present
                r = {'skin tone from': gname, 'subset': sname, 'method': m, 'contrast': f'{short(gl)} - {short(gd)}'}
                dd = {}
                for mt in METRICS:
                    jl, jd = ix[m, gl, mt], ix[m, gd, mt]
                    dd[mt] = (full_v[jl] - full_v[jd], reps[:, jl] - reps[:, jd])
                    sc = 1 if 'AUC' in mt else 100
                    dg = 3 if 'AUC' in mt else 1
                    lo, hi = rep_ci(dd[mt][1])
                    r[f'{mt}: difference [95% CI]'] = (f'{dd[mt][0] * sc:+.{dg}f} [{lo * sc:+.{dg}f}, '
                                                       f'{hi * sc:+.{dg}f}] p={rep_p(dd[mt][1]):.3g}')
                sa, sm = dd['sens (argmax)'], dd[f'sens at {SPEC_TARGET:.0%} spec within group']
                lo, hi = rep_ci(sa[1] - sm[1])
                r['argmax gap - matched-specificity gap (exploratory) [95% CI]'] = \
                    f'{(sa[0] - sm[0]) * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]'
                if m != 'baseline':
                    for mt in ('sens (argmax)', f'sens at {SPEC_TARGET:.0%} spec within group', 'AUC'):
                        jl0, jd0 = ix['baseline', gl, mt], ix['baseline', gd, mt]
                        dch = dd[mt][1] - (reps[:, jl0] - reps[:, jd0])
                        lo, hi = rep_ci(dch)
                        sc, dg = (1, 3) if 'AUC' in mt else (100, 1)
                        r[f'change of the {mt} gap vs baseline'] = \
                            (f'{(dd[mt][0] - (full_v[jl0] - full_v[jd0])) * sc:+.{dg}f} [{lo * sc:+.{dg}f}, '
                             f'{hi * sc:+.{dg}f}] p={rep_p(dch):.3g}')
                tg.append(r)
            print(f'  tone bootstrap: {gname}, {sname} done', flush=True)
    add_table('S7c_tone_within_group', pd.DataFrame(t),
              'R5: independent external images, within each skin-tone group: AUC, class-composition-adjusted AUC, '
              'Mpox-vs-Chickenpox AUC, sensitivity/FPR at the argmax, sensitivity at 95% specificity within the group '
              'and over all non-mpox images; 95% CIs by bootstrap clustered by near-duplicate group')
    add_table('S7d_tone_gaps', pd.DataFrame(tg),
              'R5: light-minus-dark differences (paired bootstrap on the same resamples), their decomposition '
              '(exploratory) and the change of each gap relative to the baseline')

    # error analysis of mpox images by skin tone
    t = []
    for gname, grp_all, levels in [groupings[0]] + [g for g in groupings if g[0] == 'label of the MCSI authors']:
        for g in levels:
            k = full & (grp_all == g) & (yi == MPOX)
            if not k.any():
                continue
            for m in PERT_METHODS:
                pm = PT[m][k].argmax(1)
                t.append({'skin tone from': gname, 'group': short(g), 'method': m, 'mpox images': int(k.sum()),
                          **{f'predicted {c}': int((pm == i).sum()) for i, c in enumerate(CLASSES)},
                          'by dataset': ', '.join(f'{d}: {int((Ei["dataset"].to_numpy()[k] == d).sum())}'
                                                  for d in ext)})
    add_table('S7e_mpox_errors_by_tone', pd.DataFrame(t), 'R5: predicted class of the independent external mpox '
                                                          'images by skin-tone group')

    # group-agnostic recalibration baselines
    neg_msld, neg_ext = labels != MPOX, full & (yi != MPOX)
    fpr_aug_msld = (OOF['tone aug +-15'][neg_msld].argmax(1) == MPOX).mean()
    fpr_aug_ext = (PT['tone aug +-15'][neg_ext].argmax(1) == MPOX).mean()
    b1 = bias_for_fpr(OOF['baseline'], labels, fpr_aug_msld)
    b2 = bias_for_fpr(PT['baseline'][full], yi[full], fpr_aug_ext)
    cands = {'baseline': PT['baseline'], 'tone aug +-15': PT['tone aug +-15'],
             f'baseline + mpox logit bias {b1:+.2f} (matched to the MSLD OOF FPR of tone aug)':
                 shift_mpox(PT['baseline'], b1),
             f'baseline + mpox logit bias {b2:+.2f} (matched to the external FPR of tone aug; oracle)':
                 shift_mpox(PT['baseline'], b2)}
    t = []
    for m, p in cands.items():
        pr_ = p.argmax(1)
        kn = full & (yi >= 0)
        r = {'model': m, '6-class acc (MSLD classes)': f'{(pr_[kn] == yi[kn]).mean() * 100:.1f}',
             'mpox sens': fmt_rate(int((pr_[full & (yi == MPOX)] == MPOX).sum()), int((full & (yi == MPOX)).sum())),
             'mpox FPR': fmt_rate(int((pr_[neg_ext] == MPOX).sum()), int(neg_ext.sum()))}
        for gname, grp_all, levels in [groupings[0]] + [g for g in groupings if g[0] == 'label of the MCSI authors']:
            for g in levels:
                kp, kq = full & (grp_all == g) & (yi == MPOX), full & (grp_all == g) & (yi != MPOX)
                r[f'sens, {short(g)} ({gname})'] = fmt_rate(int((pr_[kp] == MPOX).sum()), int(kp.sum()))
                r[f'FPR, {short(g)} ({gname})'] = fmt_rate(int((pr_[kq] == MPOX).sum()), int(kq.sum()))
        t.append(r)
    add_table('S7f_recalibration_baselines', pd.DataFrame(t),
              'R5: tone augmentation against group-agnostic recalibration (one mpox logit bias for every image), '
              'independent external images')

    # test-time tone perturbation with fixed models
    t = []
    for src, P_orig, P_pert, yy, grp in (
            ('MSLD test (fold models)', {m: np.concatenate(cvp[m]) for m in PERT_METHODS},
             {m: {k: np.concatenate(cvpert[m][k]) for k in TONE_PERTURB} for m in PERT_METHODS}, y, g_test),
            ('external (model trained on all MSLD)', {m: PT[m][full] for m in PERT_METHODS},
             {m: {k: PTP[m][k][full] for k in TONE_PERTURB} for m in PERT_METHODS}, yi[full],
             Ei['tone group'].to_numpy()[full])):
        for m in PERT_METHODS:
            for k in TONE_PERTURB:
                for _, g in ITA_GROUPS:
                    sg = grp == g
                    if not sg.any():
                        continue
                    po, pp = P_orig[m][sg], P_pert[m][k][sg]
                    pz = yy[sg] == MPOX
                    t.append({'images': src, 'model': m, 'perturbation': k, 'original tone group': short(g),
                              'n': int(sg.sum()), 'mpox n': int(pz.sum()),
                              'sens original -> perturbed': f'{(po[pz].argmax(1) == MPOX).mean() * 100:.1f} -> '
                                                            f'{(pp[pz].argmax(1) == MPOX).mean() * 100:.1f}'
                              if pz.any() else '',
                              'FPR original -> perturbed': f'{(po[~pz].argmax(1) == MPOX).mean() * 100:.1f} -> '
                                                           f'{(pp[~pz].argmax(1) == MPOX).mean() * 100:.1f}'
                              if (~pz).any() else '',
                              'mean change of p(mpox), mpox images': f'{(pp[pz, MPOX] - po[pz, MPOX]).mean():+.3f}'
                              if pz.any() else '',
                              'predictions changed %': f'{(po.argmax(1) != pp.argmax(1)).mean() * 100:.1f}'})
    add_table('S7g_test_time_tone_perturbation', pd.DataFrame(t),
              'R4/R5: fixed models applied to lighter/darker versions of the test images (CIE Lab L* shift of '
              '10/15/25 with matching b* scaling), by the tone group of the original image')

    out = Ei.drop(columns='path').copy()
    for c, (pi, _) in PE.items():
        out[[f'p {cl} | {c}' for cl in CLASSES]] = pi
    for m, p in PT.items():
        out[[f'p {cl} | {MAIN} | {m}' for cl in CLASSES]] = p
    out.to_csv(os.path.join(OUT, 'predictions_external.csv'), index=False)
    E.drop(columns='path').assign(**{f'attr {c}': AE[c].to_numpy() for c in ATTRS}).to_csv(
        os.path.join(OUT, 'external_images.csv'), index=False)
    print(f'\nDone in {(time.time() - T0) / 60:.0f} min. Files in {OUT}: {len(TABLES)} tables (*.csv), '
          'predictions_msld_cv.csv, predictions_external.csv, concept_scores_msld.csv, attributes_msld.csv, '
          'external_images.csv, duplicate_pairs_msld.csv, manual_tone_*.csv/png, fig_duplicate_pairs_by_similarity.png')


main()
