"""Figures for the slides (``results/figures/slides/*.png``), on real data.

    python scripts/reid_open_set.py --real --npz cache/slides/open_set.npz
    python scripts/reid_slide_figures.py [--only 02_lda,08_absent]

Heavy steps are computed once and kept in ``cache/slides/`` (not committed):
the EEG LDA of fold 0 and a beat-shape encoder trained on CPU on fold 0 (same
code and settings as the final members, fewer steps). Everything else reads
the committed score dumps. People are shown as "A", "B", "C" (drawn at random
among the test people of fold 0, seeded): no participant id on any figure.
Labels are in English (the deck is); 11 and 12 are the bar charts of the
baselines and final-model slides, in the deck's colours.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from reid.config import CACHE, RESULTS, SEED
from reid.final.fusion import znorm
from scripts.reid_offline_fusion import parts, test_summary
from scripts.reid_open_set import collect, final_slots

OUT = RESULTS / "figures" / "slides"
WORK = CACHE / "slides"

# reference palette (light mode): categorical slots 1-3, ink, recessive greys
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, CONTEXT = "#0b0b0b", "#52514e", "#e6e5e0", "#c9c8c2"
PEOPLE = (BLUE, ORANGE, AQUA)
DECK, DECK_LIGHT = "#339c87", "#5bdcc4"  # the deck's rank-1 / rank-5 greens
SLOT_NAMES_EN = [  # same order as reid_open_set.SLOT_NAMES
    "LDA, EEG (rest)",
    "LDA, heartbeat (rest)",
    "Network, EEG (rest)",
    "Network, heartbeat (rest)",
    "Network, breathing (rest)",
    "Network, EEG (video)",
    "Network, heartbeat (video)",
    "Network, breathing (video)",
    "LDA, EEG (video)",
    "LDA, heartbeat (video)",
    "LDA, breathing (video)",
]
SEQ = LinearSegmentedColormap.from_list(
    "seq", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "grid.color": GRID,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "figure.facecolor": "white",
    }
)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print(f"-> {OUT / name}.png", flush=True)


def fold0():
    from reid.eval.protocol import FeatureStore, build_split, load_folds
    from reid.final.raw import RAW
    from reid.inventory import load_inventory

    inv, folds = load_inventory(), load_folds()
    feats = build_split(inv, folds[0], "d1_to_d2", store=FeatureStore())
    raw = build_split(inv, folds[0], "d1_to_d2", store=FeatureStore(RAW))
    return feats, raw


def clean_beats(r: dict) -> np.ndarray:
    """Beats of a session, each z-scored, ordered from the most typical (closest
    to the median shape) to the least: a few beats with drift or noise would
    otherwise dominate an average."""
    beats = np.vstack([r[k] for k in r if k.startswith("beats_")]).astype(float)
    beats = beats[np.isfinite(beats).all(1)]
    beats = (beats - beats.mean(1, keepdims=True)) / np.maximum(
        beats.std(1, keepdims=True), 1e-9
    )
    med = np.median(beats, 0)
    return beats[np.argsort(((beats - med) ** 2).mean(1))]


def example_people(split, n: int = 3) -> list[str]:
    pids = sorted(set(split.gallery.pids) & set(split.probe.pids))
    return list(np.random.default_rng(SEED).choice(pids, n, replace=False))


# -- 01: the signals of three people on both days ------------------------------
def fig_signals(split_f, split_r) -> None:
    from reid.final.raw import RESP_RATE

    people = example_people(split_f)
    fig, axes = plt.subplots(3, 3, figsize=(13, 7.5), sharex="col")
    t_beat = np.linspace(-250, 450, 128)
    for row, (pid, color) in enumerate(zip(people, PEOPLE)):
        label = "ABC"[row]
        for day, style in ((1, "-"), (2, "--")):
            f = split_f.gallery.store.load(pid, day, "rest")
            r = split_r.gallery.store.load(pid, day, "rest")
            ec = f["w_condition"] == "rest_ec"
            psd = f["w_eeg_psd"][ec] if ec.any() else f["w_eeg_psd"]
            keep = (f["freqs"] >= 1) & (f["freqs"] <= 40)
            rel = psd[..., keep] / psd[..., keep].sum(-1, keepdims=True)
            spec = np.log10(np.nanmean(rel, axis=(0, 1)))
            axes[row, 0].plot(f["freqs"][keep], spec, style, color=color)
            beat = np.median(clean_beats(r), 0)
            axes[row, 1].plot(t_beat, beat, style, color=color, label=f"day {day}")
            resp = np.asarray(r["resp_0"], float)[: 30 * RESP_RATE]
            resp = (resp - np.nanmean(resp)) / np.nanstd(resp)
            off = 0 if day == 1 else -4.5
            axes[row, 2].plot(
                np.arange(len(resp)) / RESP_RATE, resp + off, style, color=color
            )
        axes[row, 0].set_ylabel(f"Person {label}", color=INK, fontweight="bold")
        axes[row, 2].set_yticks([0, -4.5], ["day 1", "day 2"])
        axes[row, 1].set_yticks([])
        axes[row, 0].set_yticks([])
    axes[0, 1].legend(loc="upper right")
    axes[0, 0].set_title("EEG: spectrum (eyes closed)")
    axes[0, 1].set_title("ECG: heartbeat shape (median)")
    axes[0, 2].set_title("Breathing: 30 s")
    axes[2, 0].set_xlabel("frequency (Hz)")
    axes[2, 1].set_xlabel("time around the R peak (ms)")
    axes[2, 2].set_xlabel("time (s)")
    for ax in axes[:, 0]:
        ax.axvspan(8, 12, color=GRID, zorder=0)
    axes[0, 0].text(
        10,
        axes[0, 0].get_ylim()[1],
        "alpha",
        ha="center",
        va="top",
        color=INK2,
        fontsize=9,
    )
    fig.suptitle(
        "Three people, two days: the signature comes back, not always "
        "perfectly (solid: day 1, dashed: day 2)",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "01_signals_three_people")


# -- 02: LDA, windows of the test people before / after -------------------------
def lda_windows(split) -> dict:
    path = WORK / "lda_eeg_fold0_v2.npz"
    if path.is_file():
        return dict(np.load(path, allow_pickle=False))
    from reid.baselines.b3_lda_plda import LdaModel
    from reid.baselines.common import window_matrix

    model = LdaModel(("eeg",))
    model.fit(split.train)
    pipe = model.pipe
    X, who, day = [], [], []
    people = example_people(split)
    for sset, d in ((split.gallery, 1), (split.probe, 2)):
        for i, pid in enumerate(sset.pids):
            W = window_matrix(sset.load(i), **model.feat)
            X.append(W)
            who += [people.index(pid) if pid in people else -1] * len(W)
            day += [d] * len(W)
    X = np.vstack(X)
    pre = pipe[:-1].transform(X)  # scaled + PCA: the features before the LDA
    lda = pipe.transform(X)
    S = model.score(split.gallery, split.probe)
    top1 = float((S.argmax(1) == np.arange(len(S))).mean())
    WORK.mkdir(parents=True, exist_ok=True)
    out = {
        "pca": pre,
        "lda": lda,
        "who": np.array(who),
        "day": np.array(day),
        "top1": top1,
        "n": model.n_,
    }
    np.savez(path, **out)
    return out


def embed2d(X: np.ndarray) -> np.ndarray:
    """2D map of the windows (t-SNE, cosine), the same for both panels."""
    from sklearn.manifold import TSNE

    return TSNE(
        2, perplexity=30, metric="cosine", init="pca", random_state=SEED
    ).fit_transform(X)


def fig_lda(split) -> None:
    d = lda_windows(split)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    titles = (
        "Before: raw EEG spectra (standardised)",
        "After: space learned by the LDA",
    )
    for ax, key, title in zip(axes, ("pca", "lda"), titles):
        P = embed2d(d[key])
        bg = d["who"] < 0
        ax.scatter(*P[bg].T, s=8, color=CONTEXT, lw=0, label="other people")
        for k, color in enumerate(PEOPLE):
            for day, marker in ((1, "o"), (2, "^")):
                m = (d["who"] == k) & (d["day"] == day)
                ax.scatter(
                    *P[m].T,
                    s=34,
                    color=color,
                    marker=marker,
                    edgecolor="white",
                    lw=0.8,
                    zorder=3,
                )
            m = d["who"] == k
            c = np.median(P[m], 0)
            ax.annotate(
                "ABC"[k],
                c,
                xytext=(8, 8),
                textcoords="offset points",
                color=INK,
                fontweight="bold",
                fontsize=12,
            )
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[["left", "bottom"]].set_visible(False)
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=INK2, label="day 1"),
        plt.Line2D([], [], marker="^", ls="", color=INK2, label="day 2"),
        plt.Line2D(
            [], [], marker="o", ls="", color=CONTEXT, label="other people of the fold"
        ),
    ]
    axes[1].legend(handles=handles, loc="lower right", fontsize=9)
    fig.suptitle(
        "The LDA learns the axes where people differ and where one person "
        "changes little from one day to the next",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.01,
        -0.02,
        f"One dot = one 10 s rest window; 2D map (t-SNE) of the full space. Test "
        f"people of fold 0 (never seen in training). EEG LDA alone: rank-1 "
        f"{d['top1']:.2f} on this fold ({int(d['n'])} PCA components).",
        color=INK2,
        fontsize=9,
    )
    fig.tight_layout()
    save(fig, "02_lda_before_after")


# -- 03 / 04: contrastive training of the beat encoder ---------------------------
def trained_encoder(split, modality: str = "eeg") -> dict:
    """One encoder of the final model (same code and settings, CPU, fold 0,
    no refit): training history and the test people's embeddings before
    training (the initial network, as the training starts from it) and after
    (early-stopped on the inner validation)."""
    path = WORK / f"enc_{modality}_fold0.npz"
    if path.is_file():
        return dict(np.load(path, allow_pickle=False))
    import torch

    from reid.final import EEG_POOL
    from reid.final.encoders import ENCODERS
    from reid.final.model import ContrastiveModel

    kw = {**EEG_POOL, "eval_every": 50} if modality == "eeg" else {"eval_every": 50}
    model = ContrastiveModel(modality, steps=1500, device="cpu", split_seed=SEED, **kw)
    model.fit(split.train)
    gal, prb = model._pools(split.gallery), model._pools(split.probe)
    after = model._embed_pools(gal), model._embed_pools(prb)
    # the initial network, built as in ContrastiveModel._train
    model._prepare(split.train)
    torch.manual_seed(model.seed)
    model.net = ENCODERS[modality](**model.encoder_kw)
    if hasattr(model.net, "set_normalisation"):
        X, _, _ = model._batch(np.random.default_rng(model.seed))
        with torch.no_grad():
            model.net.set_normalisation(model.net.tokens(torch.as_tensor(X)))
    before = model._embed_pools(gal), model._embed_pools(prb)
    hist = np.array(
        [(s, np.nan if l is None else l, a) for s, l, a in model.config["history"]],
        float,
    )
    out = {
        "g_after": after[0],
        "p_after": after[1],
        "g_before": before[0],
        "p_before": before[1],
        "history": hist,
    }
    WORK.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out


def sim_matrix(ax, G, P, title):
    """Cosine similarities probe x gallery (z-scored per probe), errors ringed."""
    keep = np.isfinite(G).all(1) & np.isfinite(P).all(1)
    G, P = G[keep], P[keep]
    M = znorm(P @ G.T)
    im = ax.imshow(np.clip(M, -1, 4), cmap=SEQ, vmin=-1, vmax=4)
    wrong = np.where(M.argmax(1) != np.arange(len(M)))[0]
    ax.scatter(
        M.argmax(1)[wrong], wrong, s=26, facecolor="none", edgecolor=ORANGE, lw=1.5
    )
    ax.set_title(f"{title}\n{len(M) - len(wrong)}/{len(M)} people ranked first")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("day-1 gallery")
    ax.set_ylabel("day-2 recordings")
    return im


def fig_training(split) -> None:
    d = trained_encoder(split, "eeg")
    fig = plt.figure(figsize=(15, 5.4), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1, 1])
    h = d["history"]
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(h[1:, 0], h[1:, 1], color=INK2)
    ax.set_title("Contrastive loss (training batches)")
    ax.set_ylabel("loss")
    ax.grid(axis="y")
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(h[:, 0], h[:, 2], color=BLUE, marker="o", ms=3)
    best = int(np.argmax(h[:, 2]))
    ax.scatter(h[best, 0], h[best, 2], s=60, color=BLUE, zorder=3)
    ax.annotate(
        f"kept (early stopping): {h[best, 2]:.2f}, step {int(h[best, 0])}",
        (h[best, 0], h[best, 2]),
        xytext=(8, 14),
        textcoords="offset points",
        fontsize=9,
        color=INK2,
    )
    ax.text(8, h[0, 2] - 0.12, f"start: {h[0, 2]:.2f}", fontsize=9, color=INK2)
    ax.set_title("Rank-1 on inner validation (33 people)")
    ax.set_xlabel("training step")
    ax.set_ylim(0, 1)
    ax.grid(axis="y")
    sim_matrix(
        fig.add_subplot(gs[:, 1]), d["g_before"], d["p_before"], "Network at the start"
    )
    im = sim_matrix(
        fig.add_subplot(gs[:, 2]), d["g_after"], d["p_after"], "Trained network"
    )
    fig.colorbar(im, ax=fig.axes[-1], shrink=0.7, label="similarity (z, per recording)")
    fig.suptitle(
        "EEG network: contrastive training brings out the diagonal "
        "(each person finds their other day)",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.01,
        -0.04,
        "Test people of fold 0 (never seen). Orange circles: wrong first "
        "choice. One network trained on CPU (the final model averages 10 "
        "trainings and adds 10 other judges).",
        color=INK2,
        fontsize=9,
    )
    save(fig, "04_network_training")


def fig_contrastive_scheme(split_r) -> None:
    """Schematic of one contrastive step, with real beats of three people."""
    people = example_people(split_r)
    t = np.linspace(-250, 450, 128)
    fig, ax = plt.subplots(figsize=(13, 5.6))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6)
    ax.axis("off")
    rows = [("A", 1, 0), ("A", 2, 0), ("B", 2, 1), ("C", 2, 2)]
    ys = [4.9, 3.5, 2.1, 0.7]
    emb = {}
    for (lab, day, k), y in zip(rows, ys):
        r = split_r.gallery.store.load(people[k], day, "rest")
        beats = clean_beats(r)
        crop = beats[: len(beats) // 2]  # the more typical half
        crop = crop[np.random.default_rng(SEED).choice(len(crop), 12, replace=False)]
        sub = fig.add_axes(
            ax.transData.transform_bbox(
                matplotlib.transforms.Bbox([[0.2, y - 0.55], [2.6, y + 0.55]])
            ).transformed(fig.transFigure.inverted())
        )
        for b in crop:
            sub.plot(t, b, color=PEOPLE[k], lw=0.6, alpha=0.5)
        sub.axis("off")
        ax.text(
            0.15,
            y,
            f"{lab}\nday {day}",
            ha="right",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=INK,
        )
        ax.annotate(
            "",
            (4.1, y),
            (2.75, y),
            arrowprops={"arrowstyle": "->", "color": INK2, "lw": 1.2},
        )
        emb[(lab, day)] = y
    ax.add_patch(
        matplotlib.patches.FancyBboxPatch(
            (4.15, 0.2),
            1.9,
            5.3,
            boxstyle="round,pad=0.05,rounding_size=0.15",
            fc="#f2f1ee",
            ec=INK2,
            lw=1,
        )
    )
    ax.text(
        5.1,
        2.85,
        "same\nnetwork\n(shared\nweights)",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
    )
    # embeddings on a circle-like 2D map
    pos = {
        ("A", 1): (9.2, 3.4),
        ("A", 2): (10.1, 4.1),
        ("B", 2): (8.2, 1.4),
        ("C", 2): (11.6, 1.6),
    }
    for (lab, day), y in emb.items():
        ax.annotate(
            "",
            (pos[(lab, day)][0] - 0.25, pos[(lab, day)][1]),
            (6.15, y),
            arrowprops={"arrowstyle": "->", "color": CONTEXT, "lw": 1},
        )
    for (lab, day), (x, y) in pos.items():
        k = "ABC".index(lab)
        ax.scatter(
            x,
            y,
            s=180,
            color=PEOPLE[k],
            marker="o" if day == 1 else "^",
            zorder=3,
            edgecolor="white",
        )
        ax.text(
            x + (0.22 if (lab, day) != ("A", 1) else -0.75),
            y + 0.2,
            f"{lab} d{day}",
            fontsize=10,
            color=INK,
        )
    ax.annotate(
        "",
        pos[("A", 1)],
        pos[("A", 2)],
        arrowprops={
            "arrowstyle": "<->",
            "color": BLUE,
            "lw": 2.2,
            "shrinkA": 9,
            "shrinkB": 9,
        },
    )
    ax.text(
        10.3,
        4.6,
        "pull together\n(same person, other day)",
        color=BLUE,
        fontsize=10,
        fontweight="bold",
    )
    for other in (("B", 2), ("C", 2)):
        ax.annotate(
            "",
            pos[("A", 1)],
            pos[other],
            arrowprops={
                "arrowstyle": "<->",
                "color": ORANGE,
                "lw": 1.6,
                "ls": "--",
                "shrinkA": 9,
                "shrinkB": 9,
            },
        )
    ax.text(
        9.0,
        0.35,
        "push apart (other people)",
        color=ORANGE,
        fontsize=10,
        fontweight="bold",
    )
    ax.text(
        10.0,
        5.6,
        "fingerprint space (64 dimensions)",
        ha="center",
        color=INK2,
        fontsize=10,
    )
    ax.text(
        0.2,
        5.75,
        "real heartbeats (12 per session, z-scored)",
        color=INK2,
        fontsize=10,
    )
    fig.suptitle(
        "Contrastive training: pull the two days of the same person "
        "together, push other people apart",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    save(fig, "03_contrastive_scheme")


# -- 05-07: the judges ----------------------------------------------------------
def fold_matrices(data, slots):
    """Test fold with the most probes: fused and per-slot z-scored matrices."""
    fold = max(data["test"].values(), key=lambda f: len(f["truth"]))
    Z = [znorm(np.mean([znorm(fold[m]) for m in s], 0)) for s in slots]
    return fold["truth"], Z, znorm(np.mean(Z, 0))


def fig_matrices(data, slots) -> None:
    truth, Z, F = fold_matrices(data, slots)
    pick = [0, 3, 7, 8]  # LDA EEG rest, beat net rest, resp net video, LDA EEG vid
    mats = [(SLOT_NAMES_EN[i], Z[i]) for i in pick] + [("Average of the 11 judges", F)]
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.0), layout="constrained")
    for ax, (name, M) in zip(axes, mats):
        im = ax.imshow(np.clip(M, -1, 4), cmap=SEQ, vmin=-1, vmax=4)
        wrong = np.where(M.argmax(1) != truth)[0]
        ax.scatter(
            M.argmax(1)[wrong], wrong, s=28, facecolor="none", edgecolor=ORANGE, lw=1.6
        )
        ok = len(truth) - len(wrong)
        ax.set_title(
            f"{name}\n{ok}/{len(truth)} ranked first",
            fontsize=11,
            fontweight="bold" if "Average" in name else None,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("day-1 gallery")
    axes[0].set_ylabel("day-2 recordings")
    cb = fig.colorbar(im, ax=axes, shrink=0.8)
    cb.set_label("score (z, per recording)")
    fig.suptitle(
        "Each judge scores every pair; the right person is on the diagonal. "
        "Orange circles: wrong first choice.",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    save(fig, "05_judges_matrices")


TEAL = LinearSegmentedColormap.from_list(  # the deck's green, light -> dark
    "teal", ["#ffffff", "#d3eee8", "#86cfbe", "#339c87", "#1f6b5c", "#0f3d34"]
)


def fig_judges_en(data, slots) -> None:
    """English, deck colours, sized for the method slide's figure box: two
    judges alone, then the average of the 11 judges (largest test fold)."""
    truth, Z, F = fold_matrices(data, slots)
    fig = plt.figure(figsize=(8.6, 5.0), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 0.42, 2])
    panels = [
        (fig.add_subplot(gs[0, 0]), "LDA, EEG (rest)", Z[0], 12),
        (fig.add_subplot(gs[1, 0]), "Network, heartbeat (rest)", Z[3], 12),
        (fig.add_subplot(gs[:, 2]), "Average of the 11 judges", F, 30),
    ]
    for ax, name, M, s in panels:
        ax.imshow(np.clip(M, -1, 4), cmap=TEAL, vmin=-1, vmax=4)
        wrong = np.where(M.argmax(1) != truth)[0]
        ax.scatter(M.argmax(1)[wrong], wrong, s=s, fc="none", ec=ORANGE, lw=1.4)
        ok = len(truth) - len(wrong)
        big = s > 20
        ax.set_title(
            f"{name}\n{ok}/{len(truth)} people ranked first",
            fontsize=13 if big else 10,
            fontweight="bold" if big else "normal",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("day-1 gallery", fontsize=11 if big else 9)
        ax.set_ylabel("day-2 recordings", fontsize=11 if big else 9)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color(GRID)
    mid = fig.add_subplot(gs[:, 1])
    mid.axis("off")
    mid.annotate(
        "",
        xy=(1.0, 0.5),
        xytext=(0.0, 0.5),
        xycoords="axes fraction",
        arrowprops={"arrowstyle": "-|>", "color": "#339c87", "lw": 2.5},
    )
    mid.text(
        0.5,
        0.56,
        "+ 9 other\njudges,\naveraged",
        ha="center",
        va="bottom",
        fontsize=10,
        color=INK2,
        transform=mid.transAxes,
    )
    save(fig, "10_judges_fusion_en")


def fig_complementary(data, slots) -> None:
    t = collect(data["test"], slots)
    rows = [collect(data["test"], [s])["present"]["correct"] for s in slots]
    fused_ok = t["present"]["correct"]
    acc = np.array([r.mean() for r in rows])
    order = np.argsort(-acc)
    M = np.array([rows[i] for i in order] + [fused_ok], float)
    cols = np.lexsort((-fused_ok.astype(int), -M[:-1].sum(0)))
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(16, 5.4), gridspec_kw={"width_ratios": [2.4, 1]}
    )
    cmap = LinearSegmentedColormap.from_list("ok", [ORANGE, "#dcebfb"])
    ax.imshow(
        M[:, cols], aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest"
    )
    ax.axhline(len(slots) - 0.5, color="white", lw=4)
    labels = [SLOT_NAMES_EN[i] for i in order] + ["AVERAGE"]
    ax.set_yticks(range(len(labels)), labels)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xticks([])
    ax.set_xlabel(f"the {M.shape[1]} test people (sorted)")
    ax.set_title("Who gets whom wrong? orange = wrong first choice")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    names = [SLOT_NAMES_EN[i] for i in order][::-1]
    vals = acc[order][::-1]
    y = np.arange(len(names))
    bx.barh(y, vals, color=CONTEXT, height=0.7)
    bx.barh(len(names), fused_ok.mean(), color=BLUE, height=0.7)
    for yy, v in zip(list(y) + [len(names)], list(vals) + [fused_ok.mean()]):
        bx.text(v + 0.01, yy, f"{v:.2f}", va="center", fontsize=9, color=INK)
    bx.set_yticks(list(y) + [len(names)], names + ["AVERAGE"])
    bx.get_yticklabels()[-1].set_fontweight("bold")
    chance = test_summary(parts(data["test"], slots, "z"), np.ones(len(slots)))[
        "chance_top1"
    ][0]
    bx.axvline(chance, color=INK2, ls=":", lw=1.2)
    bx.text(chance + 0.01, -0.9, f"chance {chance:.3f}", fontsize=8, color=INK2)
    bx.set_xlim(0, 1.08)
    bx.set_xlabel("rank-1 on test (208 people)")
    bx.set_title("Each judge alone vs together")
    fig.suptitle(
        "The judges get different people wrong: the average fixes almost every error",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    save(fig, "06_judges_complementary")


def fig_progress(data, slots) -> None:
    from scripts.reid_offline_fusion import variants

    members = set.intersection(*(set(f) - {"truth"} for f in data["test"].values()))
    v = variants(members, list(range(10)))
    steps = [
        ("Rest, 5 judges\n1 training", v["all5 s0"]),
        ("Rest, 5 judges\naverage of 10\ntrainings", v["all5 ens10"]),
        ("+ same-day\nvideo\n(11 judges)", slots),
    ]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for x, (name, s) in enumerate(steps):
        r = test_summary(parts(data["test"], s, "z"), np.full(len(s), 1 / len(s)))
        top, lo, hi = r["top1"]
        ax.plot([x, x], [lo, hi], color=BLUE, lw=2)
        ax.scatter(x, top, s=80, color=BLUE, zorder=3)
        ax.text(
            x + 0.08, top, f"{top:.3f}", va="center", fontsize=11, fontweight="bold"
        )
    ax.set_xticks(range(len(steps)), [s[0] for s in steps])
    ax.set_ylim(0.9, 1.0)
    ax.set_xlim(-0.4, len(steps) - 0.5)
    ax.grid(axis="y")
    ax.set_ylabel("rank-1 on test (208 people)")
    ax.set_title("Model progression (95 % bootstrap CI; chance 0.024)")
    save(fig, "07_progression")


# -- 08 / 09: open set ----------------------------------------------------------
def fig_absent(data, slots) -> None:
    import json

    res = json.loads((RESULTS / "open_set.json").read_text())
    t = collect(data["test"], slots)
    p, a = t["present"], t["absent"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 4.8))
    bins = np.linspace(0.4, 4.0, 37)
    ax.hist(p["top"], bins, color=BLUE, alpha=0.85, label="person present on day 1")
    ax.hist(a["top"], bins, color=ORANGE, alpha=0.75, label="person absent (simulated)")
    thr = res["top"]["fpir1"]
    ax.axvline(thr["threshold"], color=INK, ls="--", lw=1.4)
    ax.text(
        thr["threshold"] + 0.08,
        ax.get_ylim()[1] * 0.92,
        f"threshold (set on validation)\nabsent accepted: "
        f"{thr['fpir']:.0%}\npresent identified: {thr['dir']:.0%}",
        fontsize=9,
        va="top",
    )
    ax.set_xlabel("best gallery score (z)")
    ax.set_ylabel("people")
    ax.set_title(f"Criterion 1: the best score (AUC {res['top']['auc_test']:.2f})")
    ax.set_xlim(0.4, 4.8)
    ax.legend(loc="lower right", fontsize=9, bbox_to_anchor=(1, 0.25))
    k = np.arange(len(slots) + 1)
    w = 0.4
    bx.bar(
        k - w / 2,
        [np.mean(p["agree"] == i) for i in k],
        w,
        color=BLUE,
        label="present",
    )
    bx.bar(
        k + w / 2,
        [np.mean(a["agree"] == i) for i in k],
        w,
        color=ORANGE,
        label="absent",
    )
    bx.set_xticks(k)
    bx.set_xlabel("judges (out of 11) agreeing with the final choice")
    bx.set_ylabel("share of people")
    bx.set_title(f"Criterion 2: the judges' vote (AUC {res['agree']['auc_test']:.2f})")
    bx.legend(loc="upper center", fontsize=9)
    fig.suptitle(
        "Person absent on day 1: can we tell that nobody matches?",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.01,
        -0.04,
        "Test, 208 people: each is probed twice, with and then without "
        "their day-1 session in the gallery (44 people per gallery).",
        color=INK2,
        fontsize=9,
    )
    fig.tight_layout()
    save(fig, "08_absent_person")


def fig_absent_real() -> None:
    path = WORK / "open_set.npz"
    if not path.is_file():
        print(f"skip 09: run reid_open_set.py --real --npz {path}")
        return
    d = np.load(path)
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    bins = np.linspace(0.4, 5.0, 33)
    for key, color, label in (
        ("lda_present_top", BLUE, "present (208)"),
        ("lda_simulated_top", ORANGE, "absent, simulated (208)"),
        (
            "lda_real_top",
            AQUA,
            f"absent, real: day 2 only ({len(d['lda_real_top'])})",
        ),
    ):
        x = d[key]
        ax.hist(
            x,
            bins,
            weights=np.full(len(x), 1 / len(x)),
            histtype="step",
            lw=2.2,
            color=color,
            label=label,
        )
    ax.set_xlabel("best gallery score (z): EEG + heartbeat LDA, rest")
    ax.set_ylabel("share of recordings")
    ax.set_title("The simulation matches truly absent people")
    ax.legend(fontsize=9)
    save(fig, "09_absent_real_vs_simulated")


# -- 11 / 12: bar charts for the baselines and final-model slides ------------------
# d1 -> d2, rest, 208 test people (results/leaderboard.csv); chance = 1/N and
# 5/N averaged over the probes (5 folds of 40-44 people)
BASELINES = [
    ("Chance", 0.024, 0.120),
    ("Covariances\n(EEG)", 0.5192, 0.8029),
    ("Spectra\n(EEG)", 0.6587, 0.8606),
    ("Age + sex", 0.7131, 0.9958),
    ("LDA,\nEEG", 0.7837, 0.9087),
    ("LDA,\nall signals", 0.8269, 0.9519),
]


def ranks(data, slots) -> tuple[float, float]:
    """Rank-1 and rank-5 on test, pooled over the folds (ties count against)."""
    from scripts.reid_open_set import fused

    r1 = r5 = n = 0
    for fold in data["test"].values():
        F, t = fused(fold, slots, False), fold["truth"]
        rank = (F > F[np.arange(len(t)), t][:, None]).sum(1)
        r1, r5, n = r1 + (rank == 0).sum(), r5 + (rank < 5).sum(), n + len(t)
    return r1 / n, r5 / n


def final_rows(data, slots) -> list:
    from scripts.reid_offline_fusion import variants

    members = set.intersection(*(set(f) - {"truth"} for f in data["test"].values()))
    v = variants(members, list(range(10)))
    # one training per network, averaged over the 10 trainings
    one = np.mean([ranks(data, v[f"all5 s{k}"]) for k in range(10)], 0)
    nets = np.mean([ranks(data, v[f"all5 s{k}"][2:]) for k in range(10)], 0)
    return [
        *[b for b in BASELINES if b[0] in ("Chance", "Age + sex")],
        BASELINES[-1],
        ("3 networks", *nets),
        ("5 judges", *one),
        ("+ 10\ntrainings", *ranks(data, v["all5 ens10"])),
        ("11 judges\n(final)", *ranks(data, slots)),
    ]


def fig_bars(rows, name: str) -> None:
    """Grouped bars rank-1 / rank-5 in the deck's style, values on the bars."""
    fig, ax = plt.subplots(figsize=(9, 4.9))
    x = np.arange(len(rows))
    w = 0.38
    for k, (lab, color) in enumerate((("Rank-1", DECK), ("Rank-5", DECK_LIGHT))):
        vals = np.array([r[1 + k] for r in rows]) * 100
        ax.bar(x + (k - 0.5) * w, vals, w * 0.94, color=color, label=lab)
        for xi, v in zip(x, vals):
            ax.text(
                xi + (k - 0.5) * w,
                v + 1.2,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                color=INK,
            )
    ax.set_xticks(x, [r[0] for r in rows], fontsize=10.5)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_title(
        "Day 1 \u2192 day 2 identification per session (%)",
        loc="center",
        fontweight="normal",
        fontsize=12,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=10)
    fig.tight_layout()
    save(fig, name)


FIGS = {
    "01_signaux": lambda c: fig_signals(*c["fold0"]),
    "02_lda": lambda c: fig_lda(c["fold0"][0]),
    "03_contrastif": lambda c: fig_contrastive_scheme(c["fold0"][1]),
    "04_reseau": lambda c: fig_training(c["fold0"][1]),
    "05_matrices": lambda c: fig_matrices(*c["final"]),
    "06_juges": lambda c: fig_complementary(*c["final"]),
    "07_progression": lambda c: fig_progress(*c["final"]),
    "08_absent": lambda c: fig_absent(*c["final"]),
    "09_absent_reel": lambda c: fig_absent_real(),
    "10_judges_en": lambda c: fig_judges_en(*c["final"]),
    "11_baselines": lambda c: fig_bars(BASELINES, "11_baselines_bars"),
    "12_final": lambda c: fig_bars(final_rows(*c["final"]), "12_final_model_bars"),
}


class Ctx(dict):
    def __missing__(self, key):
        self[key] = fold0() if key == "fold0" else final_slots()
        return self[key]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", default=",".join(FIGS))
    args = ap.parse_args()
    ctx = Ctx()
    for name in args.only.split(","):
        FIGS[name](ctx)


if __name__ == "__main__":
    main()
