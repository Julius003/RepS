import json
import os
import random
import itertools

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)

from data.mbpp_plus import MBPPPlus
from scripts.extract_embeddings import extract

SEED = 0
SPLIT_FRACTIONS = {"train": 0.6, "dev": 0.2, "test": 0.2}   # split over TASKS
N_BOOT = 1000
N_RANDOM_DIRS = 50
OUT_DIR = "results"

C_COR, C_INC = "#2a9d8f", "#e76f51"
MARKERS = {"train": "o", "dev": "s", "test": "^"}

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "font.size": 10,
})


# ----------------------------------------------------------------------------------------
# Splitting
# ----------------------------------------------------------------------------------------
def split_tasks(task_ids: list, seed: int = SEED) -> dict:
    """Split by task so that all samples/pairs of a task end up in the same split."""
    tasks = sorted(set(task_ids), key=str)
    random.Random(seed).shuffle(tasks)
    n = len(tasks)
    n_train = int(n * SPLIT_FRACTIONS["train"])
    n_dev = int(n * SPLIT_FRACTIONS["dev"])
    mapping = {}
    for i, t in enumerate(tasks):
        mapping[t] = "train" if i < n_train else "dev" if i < n_train + n_dev else "test"
    return mapping


# ----------------------------------------------------------------------------------------
# Direction fitting (RepE-style, train pairs only)
# ----------------------------------------------------------------------------------------
def flipped_diffs(h_c: torch.Tensor, h_w: torch.Tensor, seed: int):
    """Randomly flip the order within each pair. Works for any shape [P, ...].
    Returns diff and orient (True: diff = correct - wrong, False: wrong - correct)."""
    g = torch.Generator().manual_seed(seed)
    wrong_first = torch.rand(h_c.shape[0], generator=g) < 0.5
    mask = wrong_first.view(-1, *[1] * (h_c.dim() - 1))
    diff = torch.where(mask, h_w, h_c) - torch.where(mask, h_c, h_w)
    return diff, ~wrong_first


def fit_directions(h_c: torch.Tensor, h_w: torch.Tensor, seed: int = SEED) -> torch.Tensor:
    """Per layer: PC1 of the centered, order-randomized difference vectors (unit norm).
    Sign is fixed on the TRAIN pairs so that correct code projects higher."""
    diff, _ = flipped_diffs(h_c, h_w, seed)  # [P, L, D]
    _, n_layers, d_model = diff.shape
    directions = torch.zeros(n_layers, d_model)
    for l in range(n_layers):
        d = diff[:, l]
        _, _, vh = torch.linalg.svd(d - d.mean(0, keepdim=True), full_matrices=False)
        v = vh[0]
        if ((h_c[:, l] - h_w[:, l]) @ v).mean() < 0:
            v = -v
        directions[l] = v
    return directions


def mean_diff_directions(h_c: torch.Tensor, h_w: torch.Tensor) -> torch.Tensor:
    """Baseline: normalized mean of (correct - wrong) per layer."""
    m = (h_c - h_w).mean(0)
    return m / m.norm(dim=-1, keepdim=True)


def project(h: torch.Tensor, directions: torch.Tensor) -> np.ndarray:
    return torch.einsum("nld,ld->nl", h, directions).numpy()  # [N, L]


# ----------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------
def auc_per_layer(y: np.ndarray, S: np.ndarray) -> np.ndarray:
    return np.array([roc_auc_score(y, S[:, l]) for l in range(S.shape[1])])


def pair_accuracy(S: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """S: [N, L]; fraction of pairs in which the correct code scores higher, per layer."""
    return (S[pairs[:, 0]] > S[pairs[:, 1]]).mean(0)


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    return float(t[np.argmax(f1)])


def clf_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "auc": float(roc_auc_score(y, s)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def prf_curve(y, s, thrs):
    pred = s[None, :] >= thrs[:, None]
    pos = y == 1
    tp = (pred & pos).sum(1)
    p = tp / np.clip(pred.sum(1), 1, None)
    r = tp / max(pos.sum(), 1)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return p, r, f1


def bootstrap_ci(y, s, thr, task_ids, n_boot=N_BOOT, seed=SEED) -> dict:
    """Cluster bootstrap over TASKS (samples of one task are not independent)."""
    rng = np.random.default_rng(seed)
    groups = [np.where(task_ids == t)[0] for t in np.unique(task_ids)]
    keys = ("auc", "precision", "recall", "f1", "balanced_accuracy")
    out = {k: [] for k in keys}
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        m = clf_metrics(y[idx], s[idx], thr)
        for k in keys:
            out[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


# ----------------------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------------------
def plot_layer_curve(res, path):
    L = np.arange(len(res["dev_auc"]))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(L, res["train_auc"], color="gray", ls="--", label="Direction: train AUC")
    ax.plot(L, res["dev_auc"], color="#264653", lw=2, label="Direction (PCA of diffs): dev AUC")
    ax.plot(L, res["md_dev_auc"], color="#e9c46a", lw=1.5, label="Mean-diff direction: dev AUC")
    ax.axhline(res["length_dev_auc"], color=C_INC, ls=":", label="Length-only baseline (dev)")
    ax.axhline(0.5, color="k", lw=0.8, alpha=0.5)
    b = res["best_layer"]
    ax.axvline(b, color=C_COR, alpha=0.6)
    ax.scatter([b], [res["dev_auc"][b]], color=C_COR, zorder=5, s=60, label=f"Selected layer {b}")
    ax.set(xlabel="Layer (resid_post)", ylabel="AUC (pointwise)", title="Layer selection on dev set")
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(path); plt.close(fig)


def plot_pca_diff(h, pidx, layer, path):
    def get(p):
        return h[p[:, 0], layer], h[p[:, 1], layer]
    d_tr, o_tr = flipped_diffs(*get(pidx["train"]), seed=SEED)
    held = np.concatenate([pidx["dev"], pidx["test"]])
    d_ho, o_ho = flipped_diffs(*get(held), seed=SEED + 1)

    pca = PCA(n_components=min(10, len(d_tr) - 1)).fit(d_tr.numpy())
    Z_tr, Z_ho = pca.transform(d_tr.numpy()), pca.transform(d_ho.numpy())
    ev = pca.explained_variance_ratio_

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for Z, o, name in ((Z_tr, o_tr.numpy(), "train"), (Z_ho, o_ho.numpy(), "dev+test")):
        mk = "o" if name == "train" else "^"
        for flag, col, lab in ((True, C_COR, "correct − incorrect"), (False, C_INC, "incorrect − correct")):
            ax.scatter(Z[o == flag, 0], Z[o == flag, 1], c=col, marker=mk, s=28, alpha=0.75,
                       edgecolor="white", linewidth=0.3, label=f"{lab} ({name})")
    ax.axvline(0, color="k", lw=0.6); ax.axhline(0, color="k", lw=0.6)
    ax.set(xlabel=f"PC1 ({ev[0]:.1%} var.)", ylabel=f"PC2 ({ev[1]:.1%} var.)",
           title=f"PCA of difference vectors (layer {layer})\nfit on train, random pair order")
    ax.legend(fontsize=7)

    ax = axes[1]
    ax.bar(np.arange(1, len(ev) + 1), ev, color="#264653")
    ax.set(xlabel="Principal component", ylabel="Explained variance ratio", title="Scree plot (train diffs)")
    fig.savefig(path); plt.close(fig)


def plot_pca_embeddings(h, y, n_tokens, split_arr, direction_scores, layer, path):
    X = h[:, layer].numpy()
    tr = split_arr == "train"
    pca = PCA(n_components=10).fit(X[tr])
    Z = pca.transform(X)
    ev = pca.explained_variance_ratio_

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.2, 1.2, 0.9]})

    # (a) colored by label, marker by split
    ax = axes[0]
    for sp, mk in MARKERS.items():
        for lab, col in ((1, C_COR), (0, C_INC)):
            m = (split_arr == sp) & (y == lab)
            ax.scatter(Z[m, 0], Z[m, 1], c=col, marker=mk, s=26, alpha=0.7, edgecolor="white", linewidth=0.3)
    handles = [Line2D([], [], marker="o", ls="", color=C_COR, label="correct"),
               Line2D([], [], marker="o", ls="", color=C_INC, label="incorrect")] + \
              [Line2D([], [], marker=mk, ls="", color="gray", label=sp) for sp, mk in MARKERS.items()]
    ax.legend(handles=handles, fontsize=8)
    ax.set(xlabel=f"PC1 ({ev[0]:.1%})", ylabel=f"PC2 ({ev[1]:.1%})",
           title=f"Embeddings on first PCs (layer {layer})\ncolor = label")

    # (b) colored by length
    ax = axes[1]
    c = np.log10(n_tokens)
    for sp, mk in MARKERS.items():
        m = split_arr == sp
        sc = ax.scatter(Z[m, 0], Z[m, 1], c=c[m], cmap="viridis", vmin=c.min(), vmax=c.max(),
                        marker=mk, s=26, alpha=0.8, edgecolor="white", linewidth=0.3)
    plt.colorbar(sc, ax=ax, label="log10(#tokens)")
    ax.set(xlabel=f"PC1 ({ev[0]:.1%})", ylabel=f"PC2 ({ev[1]:.1%})", title="Same projection, color = sequence length")

    # (c) how label-informative are the individual PCs vs. the fitted direction (train samples)
    ax = axes[2]
    names, vals = [], []
    for k in range(5):
        a = roc_auc_score(y[tr], Z[tr, k]); vals.append(max(a, 1 - a)); names.append(f"PC{k+1}")
    a = roc_auc_score(y[tr], direction_scores[tr]); vals.append(max(a, 1 - a)); names.append("direction")
    ax.bar(names, vals, color=["#8ab17d"] * 5 + ["#264653"])
    ax.axhline(0.5, color="k", lw=0.8)
    ax.set(ylim=(0.4, 1.0), ylabel="AUC (orientation-free, train)", title="Label information per axis")
    ax.tick_params(axis="x", rotation=30)
    fig.savefig(path); plt.close(fig)

    # ---- every unique pair of PC1..PC4 (no duplicates, no diagonal) ----
    n_pc = 4
    pairs = list(itertools.combinations(range(n_pc), 2))  # 6 pairs, x=PC i, y=PC j with i < j
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for ax, (i, j) in zip(axes.ravel(), pairs):
        for sp, mk in MARKERS.items():
            for lab, col in ((1, C_COR), (0, C_INC)):
                m = (split_arr == sp) & (y == lab)
                ax.scatter(Z[m, i], Z[m, j], c=col, marker=mk, s=26, alpha=0.7, edgecolor="white", linewidth=0.3)
        ax.set(xlabel=f"PC{i+1} ({ev[i]:.1%})", ylabel=f"PC{j+1} ({ev[j]:.1%})",
               title=f"PC{j+1} vs PC{i+1}")
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.splitext(path)[0] + "_grid.png"); plt.close(fig)


def plot_test_results(y, s, thr, metrics, ci, pair_c, pair_w, pair_acc, layer, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    ax = axes[0, 0]
    bins = np.linspace(s.min(), s.max(), 30)
    ax.hist(s[y == 1], bins=bins, color=C_COR, alpha=0.65, label="correct")
    ax.hist(s[y == 0], bins=bins, color=C_INC, alpha=0.65, label="incorrect")
    ax.axvline(thr, color="k", ls="--", label="threshold (from dev)")
    ax.set(xlabel="projection onto direction", ylabel="count", title="Test: score distribution")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    fpr, tpr, _ = roc_curve(y, s)
    ax.plot(fpr, tpr, color="#264653", lw=2)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.text(0.55, 0.15, f"AUC = {metrics['auc']:.3f}\n95% CI [{ci['auc'][0]:.3f}, {ci['auc'][1]:.3f}]", fontsize=9)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Test: ROC curve")

    ax = axes[1, 0]
    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    ax.imshow(cm, cmap="Blues"); ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["incorrect", "correct"],
           yticklabels=["incorrect", "correct"], xlabel="predicted", ylabel="true",
           title=f"Test: confusion matrix\nP={metrics['precision']:.2f}  R={metrics['recall']:.2f}  F1={metrics['f1']:.2f}")

    ax = axes[1, 1]
    ax.scatter(pair_w, pair_c, c="#264653", s=28, alpha=0.7, edgecolor="white", linewidth=0.3)
    lo, hi = min(pair_w.min(), pair_c.min()), max(pair_w.max(), pair_c.max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.set(xlabel="score of incorrect code", ylabel="score of correct code",
           title=f"Test pairs (above diagonal = pair correct)\npair accuracy = {pair_acc:.3f}")
    fig.suptitle(f"Held-out test results, layer {layer}", y=1.0, fontsize=12)
    fig.tight_layout()
    fig.savefig(path); plt.close(fig)


def plot_threshold_sweep(y_dev, s_dev, y_te, s_te, thr, path):
    thrs = np.linspace(min(s_dev.min(), s_te.min()), max(s_dev.max(), s_te.max()), 300)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (yy, ss, ls, nm) in ((y_dev, s_dev, "--", "dev"), (y_te, s_te, "-", "test")):
        p, r, f = prf_curve(yy, ss, thrs)
        ax.plot(thrs, p, color="#e9c46a", ls=ls, label=f"precision ({nm})")
        ax.plot(thrs, r, color="#e76f51", ls=ls, label=f"recall ({nm})")
        ax.plot(thrs, f, color="#264653", ls=ls, lw=2, label=f"F1 ({nm})")
    ax.axvline(thr, color="k", ls=":", label="chosen threshold")
    ax.set(xlabel="threshold on projection", ylabel="metric", title="Threshold sensitivity (diagnostic only)")
    ax.legend(fontsize=7, ncol=2)
    fig.savefig(path); plt.close(fig)


# ----------------------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------------------
def write_report(R: dict, path: str):
    c, t, d = R["config"], R["test_metrics"], R["data"]
    ci = R["test_ci"]
    f = lambda k: f"{t[k]:.3f} [{ci[k][0]:.3f}, {ci[k][1]:.3f}]"
    md = f"""# Correctness direction in {c['model']}: first experiment

## Data
- Tasks with at least one incorrect solution: {d['n_tasks']}; samples: {d['n_samples']} ({d['n_correct']} correct, {d['n_incorrect']} incorrect); pairs: {d['n_pairs']}.
- Split by task (seed {SEED}): train {d['split']['train']}, dev {d['split']['dev']}, test {d['split']['test']} tasks.
- Max. incorrect solutions per task: {c['max_incorrect_per_task']}.
- Mean #tokens: correct {d['mean_tokens_correct']:.0f}, incorrect {d['mean_tokens_incorrect']:.0f}.
- TODO: describe how the incorrect solutions were generated and verified against the MBPP+ tests.

## Embedding construction
- Model: {c['model']} ({c['dtype']}).
- Template: `Task: {{task}}\\nCode:\\n```python\\n{{code}}\\n```` (the word "correctness" is never mentioned; template hash {c['template_hash']}).
- Position: last token of the sequence (closing ``` fence). Pooling: none.
- Layer: `{c['hook']}` of block l (embedding layer excluded); one vector of dimension {R['d_model']} per layer.

## Method
1. Difference vectors (correct − incorrect) per train pair, order randomly flipped, centered per layer.
2. Direction = first principal component (SVD) of these differences; sign fixed on train so that correct code projects higher.
3. Score of a sample = dot product of its embedding with the direction.
4. Layer chosen by dev AUC (pointwise). Threshold chosen on dev to maximize F1 (positive class = correct). The test set is evaluated once, at that layer and threshold.
5. 95% CIs by task-level bootstrap ({N_BOOT} resamples).

## Results (test set, layer {R['best_layer']})
| metric | value [95% CI] |
|---|---|
| AUC | {f('auc')} |
| Precision | {f('precision')} |
| Recall | {f('recall')} |
| F1 | {f('f1')} |
| Balanced accuracy | {f('balanced_accuracy')} |
| Pairwise accuracy | {R['test_pair_acc']:.3f} |

Baselines on test: length only AUC = {R['length_test_auc']:.3f}; mean-difference direction AUC = {R['md_test_auc']:.3f}; random directions AUC = {R['random_test_auc_mean']:.3f} ± {R['random_test_auc_std']:.3f}.
Dev AUC at the selected layer: {R['dev_auc'][R['best_layer']]:.3f}; train AUC: {R['train_auc'][R['best_layer']]:.3f}.

Figures: `layer_curve.png`, `pca_diff.png`, `pca_embeddings.png`, `test_results.png`, `threshold_sweep.png`.

## Limitations
- Small N relative to the dimensionality ({R['d_model']}): see the gap between train and dev AUC.
- Possible confound: reference solutions (human-written) vs. incorrect solutions (model-generated) could differ in style/length; see the length baseline.
- Only the stimulus template was used, not the evaluation prompt (paper Listing 6).
"""
    with open(path, "w") as fh:
        fh.write(md)


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = extract(MBPPPlus())
    h = data["h"].float()                              # [N, L, D]
    meta = data["samples"]
    pairs = data["pairs"].numpy()
    N, _, D = h.shape

    task_list = [m["task_id"] for m in meta]
    task_arr = np.array(task_list)
    y = np.array([m["label"] for m in meta])
    n_tokens = np.array([m["n_tokens"] for m in meta], dtype=float)

    task_split = split_tasks(task_list)
    split_arr = np.array([task_split[t] for t in task_list])
    idx = {k: np.where(split_arr == k)[0] for k in SPLIT_FRACTIONS}
    pair_split = split_arr[pairs[:, 0]]
    pidx = {k: pairs[pair_split == k] for k in SPLIT_FRACTIONS}
    for k in SPLIT_FRACTIONS:
        print(f"{k}: {len(idx[k])} samples ({y[idx[k]].sum()} correct), {len(pidx[k])} pairs")

    # --- fit on train only -------------------------------------------------------------
    tp = pidx["train"]
    directions = fit_directions(h[tp[:, 0]], h[tp[:, 1]])
    md_dirs = mean_diff_directions(h[tp[:, 0]], h[tp[:, 1]])
    S = project(h, directions)                         # [N, L]
    S_md = project(h, md_dirs)

    # --- layer selection on dev ----------------------------------------------------------
    train_auc = auc_per_layer(y[idx["train"]], S[idx["train"]])
    dev_auc = auc_per_layer(y[idx["dev"]], S[idx["dev"]])
    md_dev_auc = auc_per_layer(y[idx["dev"]], S_md[idx["dev"]])
    best = int(dev_auc.argmax())

    # length baseline (sign fixed on train)
    len_sign = 1.0 if roc_auc_score(y[idx["train"]], n_tokens[idx["train"]]) >= 0.5 else -1.0
    len_dev_auc = roc_auc_score(y[idx["dev"]], len_sign * n_tokens[idx["dev"]])
    len_test_auc = roc_auc_score(y[idx["test"]], len_sign * n_tokens[idx["test"]])

    # --- threshold on dev, single test evaluation ----------------------------------------
    s = S[:, best]
    thr = best_f1_threshold(y[idx["dev"]], s[idx["dev"]])
    te = idx["test"]
    test_metrics = clf_metrics(y[te], s[te], thr)
    test_ci = bootstrap_ci(y[te], s[te], thr, task_arr[te])
    test_pair_acc = float(pair_accuracy(S[:, best:best + 1], pidx["test"])[0])
    dev_metrics = clf_metrics(y[idx["dev"]], s[idx["dev"]], thr)

    # baselines at selected layer
    md_test_auc = roc_auc_score(y[te], S_md[te, best])
    rng = torch.Generator().manual_seed(SEED)
    rand_aucs = []
    for _ in range(N_RANDOM_DIRS):
        v = torch.randn(D, generator=rng); v /= v.norm()
        sc = (h[:, best] @ v).numpy()
        sign = 1.0 if (sc[tp[:, 0]] - sc[tp[:, 1]]).mean() >= 0 else -1.0   # sign fixed on train pairs
        rand_aucs.append(roc_auc_score(y[te], sign * sc[te]))

    print(f"\nBest layer (dev AUC): {best}  dev AUC={dev_auc[best]:.3f}  train AUC={train_auc[best]:.3f}")
    print(f"Threshold (dev F1): {thr:.3f}  dev F1={dev_metrics['f1']:.3f}")
    print("TEST:", json.dumps(test_metrics, indent=1))
    print("TEST CI:", json.dumps(test_ci))

    # --- plots -------------------------------------------------------------------------
    plot_layer_curve({"train_auc": train_auc, "dev_auc": dev_auc, "md_dev_auc": md_dev_auc,
                      "length_dev_auc": len_dev_auc, "best_layer": best},
                     f"{OUT_DIR}/layer_curve.png")
    plot_pca_diff(h, pidx, best, f"{OUT_DIR}/pca_diff.png")
    plot_pca_embeddings(h, y, n_tokens, split_arr, s, best, f"{OUT_DIR}/pca_embeddings.png")
    plot_test_results(y[te], s[te], thr, test_metrics, test_ci,
                      s[pidx["test"][:, 0]], s[pidx["test"][:, 1]], test_pair_acc, best,
                      f"{OUT_DIR}/test_results.png")
    plot_threshold_sweep(y[idx["dev"]], s[idx["dev"]], y[te], s[te], thr, f"{OUT_DIR}/threshold_sweep.png")

    # --- save results + report ---------------------------------------------------------
    R = {
        "config": data["config"], "d_model": D, "best_layer": best, "threshold": thr,
        "train_auc": train_auc.tolist(), "dev_auc": dev_auc.tolist(), "md_dev_auc": md_dev_auc.tolist(),
        "dev_metrics": dev_metrics, "test_metrics": test_metrics, "test_ci": test_ci,
        "test_pair_acc": test_pair_acc,
        "length_test_auc": float(len_test_auc), "md_test_auc": float(md_test_auc),
        "random_test_auc_mean": float(np.mean(rand_aucs)), "random_test_auc_std": float(np.std(rand_aucs)),
        "data": {
            "n_tasks": len(set(task_list)), "n_samples": N, "n_correct": int(y.sum()),
            "n_incorrect": int((1 - y).sum()), "n_pairs": len(pairs),
            "split": {k: len({task_list[i] for i in idx[k]}) for k in idx},
            "mean_tokens_correct": float(n_tokens[y == 1].mean()),
            "mean_tokens_incorrect": float(n_tokens[y == 0].mean()),
        },
    }
    with open(f"{OUT_DIR}/results.json", "w") as fh:
        json.dump(R, fh, indent=2)
    write_report(R, f"{OUT_DIR}/report.md")
    print(f"\nSaved plots, results.json and report.md to {OUT_DIR}/")


if __name__ == "__main__":
    main()
