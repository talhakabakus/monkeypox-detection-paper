"""Draw the manuscript figures from the final_experiments.py CSV outputs.

Usage:  python3 figures/make_figures.py   (run from the project folder)
Input:  pilot_outputs/final_rev1/*.csv
Output: figures/fig*.png (600 DPI) and figures/fig*.pdf (vector)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "pilot_outputs", "final_rev1")
OUT = HERE
MAIN = "LP concat monet+siglip2_so400m"
CLASSES = ["Chickenpox", "Cowpox", "HFMD", "Healthy", "Measles", "Mpox"]

# Palette (validated default categorical order) and inks
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SEQ = LinearSegmentedColormap.from_list("seq", ["#fcfcfb", "#cde2fb", "#86b6ef", "#2a78d6", "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", [BLUE, "#f0efec", RED])
MM = 1 / 25.4
SINGLE, DOUBLE = 90 * MM, 190 * MM

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.facecolor": "white",
})


def read(name):
    return pd.read_csv(os.path.join(DATA, name))


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", name)


def panel(ax, letter, y=1.02):
    ax.text(-0.02, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")


def hgrid(ax):
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- Figure 1
def fig1_method():
    fig, ax = plt.subplots(figsize=(DOUBLE, 82 * MM))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, title, body, edge):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc="white", ec=edge, lw=1.0))
        ax.add_patch(FancyBboxPatch((x, y + h - 4.2), w, 4.2, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=edge, ec=edge, lw=1.0))
        ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="center", color="white", fontsize=7, fontweight="bold")
        ax.text(x + 1.4, y + h - 5.4, body, ha="left", va="top", fontsize=6.2, color=INK, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, mutation_scale=8))

    # Row 1: training pipeline
    box(0, 23, 21, 21, "1  Data",
        "MSLD v2.0\n754 images, 6 classes\nOfficial patient-level\n5-fold split\n\nTrain / validation / test", BLUE)
    box(26, 23, 21, 21, "2  Leakage control",
        "Exact copies: MD5\nNear copies: 16×16 aHash,\nHamming ≤ 10\nRemoved across\ntrain / val / test", BLUE)
    box(52, 23, 22, 21, "3  Frozen encoders",
        "MONET (dermatology)\nSigLIP2-SO400M\n+ 5 comparison encoders\n(DenseNet201, DINOv2, DINOv3,\nBiomedCLIP, SigLIP)\nFeatures concatenated", BLUE)
    box(79, 23, 21, 21, "4  Linear probe",
        "Logistic regression\nC and temperature by\ninner 5-fold CV (train only)\nValidation: thresholds,\nconformal calibration", BLUE)
    for x0, x1 in ((21, 26), (47, 52), (74, 79)):
        arrow(x0 + 0.3, 33.5, x1 - 0.3, 33.5)

    # Row 2: evaluation
    box(0, 0, 23, 19.5, "A  Benchmark (MSLD CV)",
        "7 encoders + 2 fusions\nCorrected t-test + Holm,\nMcNemar, bootstrap CI\nCalibration, selective\nprediction, conformal sets", ORANGE)
    box(25.6, 0, 23, 19.5, "B  External validation",
        "MSID + MCSI\nCopies of MSLD removed\n(160 images)\n1005 independent images\nUnseen class: acne (n = 100)", ORANGE)
    box(51.2, 0, 23, 19.5, "C  Shortcut audit",
        "Zero-shot concept scores\nImage attributes, ITA\nCentre / skin / background\nmasking\nAttribute-only models", ORANGE)
    box(76.8, 0, 23.2, 19.5, "D  Skin-tone analysis",
        "ITA groups: light,\nintermediate, dark\nWithin-group AUC,\nsensitivity at 95% specificity\nReweighting,\ntone augmentation", ORANGE)
    ax.plot([11.5, 89.5], [21.2, 21.2], color=INK2, lw=0.9)
    ax.plot([89.5, 89.5], [23, 21.2], color=INK2, lw=0.9)
    for xc in (11.5, 37.1, 62.7, 89.5):
        arrow(xc, 21.2, xc, 19.8)
    save(fig, "fig1_method_overview")


# ---------------------------------------------------------------- Figure 2
def fig2_ita():
    msld = read("attributes_msld.csv")[["label", "ITA"]].rename(columns={"label": "class"})
    ext = read("external_images.csv")
    ext = ext[ext["independent"].astype(str) == "True"][["class", "ITA"]]
    order = CLASSES + ["Acne"]
    fig, ax = plt.subplots(figsize=(DOUBLE, 70 * MM))
    rng = np.random.default_rng(0)
    width = 0.34
    for i, cls in enumerate(order):
        for k, (df, col, label) in enumerate(((msld, BLUE, "MSLD v2.0"), (ext, ORANGE, "External (independent)"))):
            v = df.loc[df["class"] == cls, "ITA"].dropna().to_numpy()
            if len(v) == 0:
                continue
            x = i + (k - 0.5) * (width + 0.06)
            ax.scatter(x + rng.uniform(-width / 2.6, width / 2.6, len(v)), v, s=2.2, color=col, alpha=0.45,
                       lw=0, zorder=2, rasterized=True)
            ax.boxplot(v, positions=[x], widths=width, showfliers=False, patch_artist=True, zorder=3,
                       boxprops=dict(facecolor="none", edgecolor=col, lw=1.0),
                       medianprops=dict(color=INK, lw=1.2), whiskerprops=dict(color=col, lw=0.9),
                       capprops=dict(color=col, lw=0.9))
            ax.text(x, -112, f"n={len(v)}", ha="center", va="bottom", fontsize=5.5, color=MUTED)
    for y in (10, 41):
        ax.axhline(y, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_xlim(-0.6, len(order) + 0.35)
    ax.set_ylim(-115, 95)
    for y, t in ((68, "light (ITA > 41°)"), (25.5, "intermediate"), (-30, "dark (ITA ≤ 10°)")):
        ax.text(len(order) + 0.33, y, t, ha="right", va="center", fontsize=6, color=INK2, style="italic")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([c if c != "Acne" else "Acne\n(external only)" for c in order])
    ax.set_ylabel("Individual typology angle, ITA (°)")
    hgrid(ax)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="s", ls="", mfc="none", label="MSLD v2.0"),
                       Line2D([], [], color=ORANGE, marker="s", ls="", mfc="none", label="External, independent (MSID + MCSI)")],
              loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, handletextpad=0.3)
    save(fig, "fig3_ita_by_class")


# ---------------------------------------------------------------- Figure 3
def fig3_concepts():
    prof = read("S4a_concept_profiles.csv")
    auc = read("S4b_concepts_mpox_vs_chickenpox.csv")
    auc["auc"] = auc["AUC [95% CI]"].str.extract(r"^([\d.]+)").astype(float)
    ci = auc["AUC [95% CI]"].str.extract(r"\[([\d.]+), ([\d.]+)\]").astype(float)
    auc["lo"], auc["hi"] = ci[0], ci[1]
    auc = auc.sort_values("auc").reset_index(drop=True)
    prof = prof.set_index("concept").loc[auc["concept"]]
    z = prof[CLASSES].apply(lambda s: s.astype(str).str.replace("+", "", regex=False).astype(float)).to_numpy()

    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 125 * MM), sharey=True,
                               gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.06))
    lim = np.nanmax(np.abs(z))
    im = a.imshow(z, cmap=DIV, vmin=-lim, vmax=lim, aspect="auto")
    a.set_xticks(range(len(CLASSES)))
    a.set_xticklabels(CLASSES, rotation=35, ha="right")
    a.set_yticks(range(len(auc)))
    a.set_yticklabels(auc["concept"])
    a.tick_params(length=0)
    for s in a.spines.values():
        s.set_visible(False)
    for i in range(z.shape[0]):
        for j in range(z.shape[1]):
            a.text(j, i, f"{z[i, j]:+.1f}", ha="center", va="center", fontsize=4.8,
                   color="white" if abs(z[i, j]) > 0.65 * lim else INK)
    cb = fig.colorbar(im, cax=a.inset_axes([0, -0.17, 1, 0.022]), orientation="horizontal")
    cb.set_label("Mean concept score (z, across all images)")
    cb.outline.set_visible(False)
    a.set_title("Concept profile by class", pad=6)
    panel(a, "a")

    y = np.arange(len(auc))
    sig = (auc["lo"] > 0.5) | (auc["hi"] < 0.5)
    b.hlines(y, auc["lo"], auc["hi"], color=np.where(sig, INK2, AXIS), lw=1.0)
    b.scatter(auc["auc"], y, s=14, color=np.where(auc["auc"] > 0.5, GREEN, BLUE),
              edgecolor="white", lw=0.6, zorder=3)
    b.axvline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)))
    b.set_xlim(0.15, 0.9)
    b.set_xlabel("AUC, Mpox vs Chickenpox [95% CI]")
    b.grid(axis="x", color=GRID, lw=0.5)
    b.set_axisbelow(True)
    b.tick_params(axis="y", length=0)
    b.text(0.48, len(auc) - 1, "← higher in Chickenpox", ha="right", va="center", fontsize=6, color=BLUE)
    b.text(0.52, 0, "higher in Mpox →", ha="left", va="center", fontsize=6, color=GREEN)
    b.set_title("Concepts separating Mpox from Chickenpox", pad=6)
    panel(b, "b")
    save(fig, "fig2_concepts")


# ---------------------------------------------------------------- Figure 4
def fig4_confusion():
    cm = read("S6d_external_confusion.csv")
    subsets = [("msid-monkeypox-skin-images-dataset", "MSID"), ("mcsi-mpox-close-skin-images", "MCSI")]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 72 * MM), gridspec_kw=dict(wspace=0.6))
    for ax, (key, title), letter in zip(axes, subsets, "ab"):
        d = cm[cm["subset"] == key].set_index("true class")
        rows = [c for c in CLASSES + ["Acne"] if c in d.index]
        d = d.loc[rows]
        title = f"{title} (n = {int(d['n'].sum())})"
        counts = d[CLASSES].to_numpy()
        pct = 100 * counts / d["n"].to_numpy()[:, None]
        ax.imshow(pct, cmap=SEQ, vmin=0, vmax=100, aspect="auto")
        for i in range(len(rows)):
            for j in range(len(CLASSES)):
                if counts[i, j] == 0:
                    continue
                ax.text(j, i, (f"{pct[i, j]:.0f}%" if pct[i, j] >= 0.5 else "<1%") + f"\n({counts[i, j]})", ha="center", va="center", fontsize=5.3,
                        color="white" if pct[i, j] > 55 else INK, linespacing=1.1)
        ax.set_xticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=35, ha="right")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{r} ({int(n)})" for r, n in zip(rows, d["n"])])
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class (n)")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, pad=6)
        panel(ax, letter)
    save(fig, "fig4_external_confusion")


# ---------------------------------------------------------------- Figure 5
def roc(y, s):
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    distinct = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp = np.cumsum(y)[distinct]
    fp = np.cumsum(1 - y)[distinct]
    tpr = np.r_[0, tp / y.sum()]
    fpr = np.r_[0, fp / (1 - y).sum()]
    return fpr, tpr, np.trapezoid(tpr, fpr)


def fig5_roc_by_tone():
    p = read("predictions_external.csv")
    methods = [("baseline", "Baseline", BLUE, "-"), ("tone aug +-15", "Tone augmentation ±15", ORANGE, "--")]
    groups = [("light (ITA > 41)", "Light (ITA > 41°)"), ("intermediate (10-41)", "Intermediate"),
              ("dark (ITA <= 10)", "Dark (ITA ≤ 10°)")]
    y_all = (p["class"] == "Mpox").to_numpy().astype(int)
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 68 * MM), sharey=True, gridspec_kw=dict(wspace=0.08))
    report = []
    for ax, (g, gname), letter in zip(axes, groups, "abc"):
        m = (p["tone group"] == g).to_numpy()
        y = y_all[m]
        for key, name, col, ls in methods:
            cols = [f"p {c} | {MAIN} | {key}" for c in CLASSES]
            prob = p[cols].to_numpy()
            score = prob[:, CLASSES.index("Mpox")]
            # common threshold: 95% specificity on all external non-mpox images
            thr = np.quantile(score[y_all == 0], 0.95, method="higher")
            fpr, tpr, a = roc(y, score[m])
            ax.plot(fpr, tpr, color=col, lw=1.4, ls=ls, label=name)
            ax.text(0.39, 0.30 - 0.07 * [k for k, *_ in methods].index(key), f"AUC {a:.3f}", ha="right",
                    va="center", fontsize=6.5, color=col, fontweight="bold")
            pred = prob[m].argmax(1) == CLASSES.index("Mpox")
            sx, sy = pred[y == 0].mean(), pred[y == 1].mean()
            ax.scatter(sx, sy, s=22, marker="o", color=col, edgecolor="white", lw=0.8, zorder=5)
            hx, hy = (score[m][y == 0] > thr).mean(), (score[m][y == 1] > thr).mean()
            ax.scatter(hx, hy, s=34, marker="D", facecolor="white", edgecolor=col, lw=1.1, zorder=4)
            report.append((gname, name, int(y.sum()), int((1 - y).sum()), round(a, 3),
                           round(100 * sy, 1), round(100 * hy, 1)))
        ax.plot([0, 1], [0, 1], color=AXIS, lw=0.6, ls=(0, (3, 2)))
        ax.set_xlim(-0.01, 0.4)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("False-positive rate")
        ax.set_title(f"{gname}\n{int(y.sum())} mpox / {int((1 - y).sum())} other images", pad=6, linespacing=1.4)
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        panel(ax, letter, y=1.085)
    axes[0].set_ylabel("Mpox sensitivity (true-positive rate)")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=1.4, label="Baseline"),
                        Line2D([], [], color=ORANGE, lw=1.4, ls="--", label="Tone augmentation ±15"),
                        Line2D([], [], marker="o", color=INK2, ls="", mec="white", ms=5, label="argmax decision"),
                        Line2D([], [], marker="D", color=INK2, ls="", mfc="white", ms=4.5,
                               label="threshold for 95% specificity (all external non-mpox)")],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.08), handlelength=2.2)
    save(fig, "fig5_roc_by_skin_tone")
    print(pd.DataFrame(report, columns=["group", "method", "mpox n", "other n", "AUC", "sens argmax", "sens 95% spec"]))


# ---------------------------------------------------------------- Supplementary figure
def figS_reliability():
    p = read("predictions_msld_cv.csv")
    models = [("LP densenet201", "DenseNet201", ORANGE), ("LP siglip2_so400m", "SigLIP2", AQUA), (MAIN, "MONET+SigLIP2", BLUE)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 72 * MM), gridspec_kw=dict(wspace=0.28))
    for cfg, name, col in models:
        d = p[p["config"] == cfg]
        prob = d[[f"p {c}" for c in CLASSES]].to_numpy()
        y = d["y"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
        conf, pred = prob.max(1), prob.argmax(1)
        correct = (pred == y).astype(float)
        edges = np.quantile(conf, np.linspace(0, 1, 9))
        idx = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, 7)
        xs = [conf[idx == k].mean() for k in range(8) if (idx == k).any()]
        ys = [correct[idx == k].mean() for k in range(8) if (idx == k).any()]
        a.plot(xs, ys, color=col, lw=1.4, marker="o", ms=3.5, mec="white", mew=0.6, label=name)
        order = np.argsort(-conf)
        cov = np.arange(1, len(conf) + 1) / len(conf)
        risk = 1 - np.cumsum(correct[order]) / np.arange(1, len(conf) + 1)
        b.plot(cov * 100, risk * 100, color=col, lw=1.4, label=name)
    a.plot([0, 1], [0, 1], color=AXIS, lw=0.6, ls=(0, (3, 2)))
    b.axvline(80, color=INK2, lw=0.6, ls=(0, (3, 2)))
    b.text(79, 19, "refer 20%", ha="right", fontsize=6, color=INK2)
    a.set_xlabel("Mean confidence (8 equal-count bins)")
    a.set_ylabel("Accuracy in bin")
    a.set_title("Reliability (MSLD 5-fold test sets)", pad=6)
    a.legend(loc="upper left")
    b.set_xlabel("Coverage (%) — remaining cases referred")
    b.set_ylabel("Error rate on retained cases (%)")
    b.set_title("Risk–coverage", pad=6)
    b.legend(loc="upper left")
    for ax, letter in ((a, "a"), (b, "b")):
        ax.grid(color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        panel(ax, letter)
    save(fig, "figS1_reliability_selective")


if __name__ == "__main__":
    fig1_method()
    fig2_ita()
    fig3_concepts()
    fig4_confusion()
    fig5_roc_by_tone()
    figS_reliability()
