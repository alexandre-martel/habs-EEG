"""Figures of the short paper (aggregates only, no participant id).

    python scripts/reid_paper_figures.py

Reads the committed score dumps of the final model (``results/gpu/*/scores``)
and the run records of the baselines (``results/runs``). Writes
``results/figures/paper/fig{1,2,3}.png`` (600 dpi, sized for an A4
two-column paper) and ``numbers.json`` (every number quoted in the paper that
is computed here).
"""

from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from reid.config import RESULTS, SEED
from reid.eval.metrics import Block, gallery_size_curve
from scripts.reid_offline_fusion import variants
from scripts.reid_open_set import collect, final_slots, fused

OUT = RESULTS / "figures" / "paper"
INK, INK2, GRID = "#1f2328", "#59636e", "#d0d7de"
TEAL, TEAL_L, GRAY, ORANGE = "#1f7a68", "#8fcfbf", "#a8b0b8", "#d9622b"
SEQ = LinearSegmentedColormap.from_list("seq", ["#eef7f4", "#1f7a68"])
plt.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 7,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "axes.edgecolor": INK2,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.fontsize": 6.3,
        "legend.frameon": False,
        "savefig.dpi": 600,
    }
)
FULL = 7.05  # inches, text width of the A4 two-column layout

JUDGES = [  # same order as reid_open_set.SLOT_NAMES
    ("EEG", "LDA", "rest"),
    ("Heartbeat", "LDA", "rest"),
    ("EEG", "Network", "rest"),
    ("Heartbeat", "Network", "rest"),
    ("Breathing", "Network", "rest"),
    ("EEG", "Network", "video"),
    ("Heartbeat", "Network", "video"),
    ("Breathing", "Network", "video"),
    ("EEG", "LDA", "video"),
    ("Heartbeat", "LDA", "video"),
    ("Breathing", "LDA", "video"),
]


def ranks(data, slots) -> np.ndarray:
    """Rank of the true day-1 session for every test probe (0 = rank 1). Ties
    count half, a probe without a score for its true match counts as a miss."""
    out = []
    for fold in data["test"].values():
        F, t = fused(fold, slots, False), fold["truth"]
        F = np.where(np.isnan(F), -np.inf, F)
        tt = F[np.arange(len(t)), t]
        rk = (F > tt[:, None]).sum(1) + 0.5 * ((F == tt[:, None]).sum(1) - 1)
        out.append(np.where(np.isinf(tt), F.shape[1], rk))
    return np.concatenate(out)


def summary(rk: np.ndarray, rng) -> dict:
    r1 = (rk == 0).astype(float)
    boot = [r1[rng.integers(0, len(r1), len(r1))].mean() for _ in range(2000)]
    return {
        "top1": round(float(r1.mean()), 4),
        "top1_ci": [round(float(x), 4) for x in np.percentile(boot, [2.5, 97.5])],
        "top5": round(float((rk < 5).mean()), 4),
        "mrr": round(float((1 / (rk + 1)).mean()), 4),
    }


def run_record(name: str) -> dict:
    path = max(glob.glob(str(RESULTS / "runs" / f"*_{name}_d1_to_d2_rest.json")))
    return json.loads(Path(path).read_text())


def numbers(data, slots) -> dict:
    rng = np.random.default_rng(SEED)
    members = set.intersection(*(set(f) - {"truth"} for f in data["test"].values()))
    v = variants(members, list(range(10)))
    one = [ranks(data, v[f"all5 s{k}"]) for k in range(10)]
    nets = [ranks(data, v[f"all5 s{k}"][2:]) for k in range(10)]
    n = {
        "judges": [summary(ranks(data, [s]), rng) for s in slots],
        "nets3_one_training": {
            "top1": float(np.mean([(r == 0).mean() for r in nets])),
            "top5": float(np.mean([(r < 5).mean() for r in nets])),
        },
        "all5_one_training": {
            "top1": float(np.mean([(r == 0).mean() for r in one])),
            "top5": float(np.mean([(r < 5).mean() for r in one])),
        },
        "all5_ens10": summary(ranks(data, v["all5 ens10"]), rng),
        "final": summary(ranks(data, slots), rng),
        "rest_only_lda2": summary(ranks(data, slots[:2]), rng),
        "video_only": summary(ranks(data, slots[5:]), rng),
        "gallery_sizes": [fold["truth"].size for fold in data["test"].values()],
    }
    blocks = [
        Block(fused(f, slots, False), f["truth"], False) for f in data["test"].values()
    ]
    n["final_gallery"] = gallery_size_curve(
        blocks, sizes=(2, 5, 10, 15, 20, 25, 30, 35)
    )
    for name in (
        "control_demographics",
        "b2_tangent_fb_ec",
        "b1_abs_ec+eo",
        "b3_lda_eeg",
        "b3_lda_all",
    ):
        r = run_record(name)
        n[name] = {
            "top1": r["pooled"]["top1"]["value"],
            "top1_ci": r["pooled"]["top1"]["ci"],
            "top5": r["pooled"]["top5"]["value"],
            "gallery": r["gallery_size"],
        }
    t = collect(data["test"], slots)
    n["open_present"] = t["present"]["top"].round(3).tolist()
    n["open_absent"] = t["absent"]["top"].round(3).tolist()
    n["correct"] = [
        collect(data["test"], [s])["present"]["correct"].tolist() for s in slots
    ]
    n["fused_correct"] = t["present"]["correct"].tolist()
    return n


# -- figure 1: the final model --------------------------------------------------
def box(
    ax, x, y, w, h, text, fc="white", ec=GRID, size=6.5, weight="normal", color=INK
):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", fc=fc, ec=ec, lw=0.7
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=size,
        fontweight=weight,
        color=color,
        linespacing=1.25,
    )


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK2
        )
    )


def fig1(n: dict) -> None:
    fig = plt.figure(figsize=(FULL, 2.05))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 128)
    ax.set_ylim(0, 41)
    ax.axis("off")

    # inputs
    ax.text(
        1,
        38.2,
        "Input: one day-2 session,\nscored against every day-1 session",
        fontsize=6.5,
        va="top",
        color=INK,
        fontweight="bold",
    )
    box(ax, 1, 21, 26, 8, "Resting state\n30 s eyes open, 60 s closed", fc="#f6f8fa")
    box(ax, 1, 10, 26, 8, "Video task, same session\n~14 min, 36 clips", fc="#f6f8fa")
    ax.text(
        14,
        6.0,
        "EEG (62 ch) · ECG beats\n· respiration belt",
        ha="center",
        va="center",
        fontsize=6,
        color=INK2,
    )

    # judge grid: rows = signal, cols = (rest LDA, rest net, video LDA, video net)
    cols = [
        ("LDA", "rest"),
        ("Network", "rest"),
        ("LDA", "video"),
        ("Network", "video"),
    ]
    rows = ["EEG", "Heartbeat", "Breathing"]
    x0, y0, cw, ch = 43, 5, 13.5, 8.6
    top1 = {JUDGES[i]: n["judges"][i]["top1"] for i in range(len(JUDGES))}
    ax.text(
        x0 + 2 * cw,
        38.2,
        "11 judges trained separately (cell: rank-1 of the judge alone)",
        ha="center",
        va="top",
        fontsize=6.5,
        fontweight="bold",
        color=INK,
    )
    for j, (kind, task) in enumerate(cols):
        ax.text(
            x0 + (j + 0.5) * cw,
            y0 + 3 * ch + 1.2,
            f"{kind}\n{task}",
            ha="center",
            va="bottom",
            fontsize=6,
            color=INK2,
            linespacing=1.1,
        )
    ax.plot(
        [x0 + 2 * cw] * 2,
        [y0 - 0.5, y0 + 3 * ch + 0.5],
        color=INK2,
        lw=0.6,
        ls=(0, (2, 2)),
    )
    for i, sig in enumerate(rows):
        y = y0 + (2 - i) * ch
        ax.text(
            x0 - 1.2, y + ch / 2, sig, ha="right", va="center", fontsize=6.5, color=INK
        )
        for j, (kind, task) in enumerate(cols):
            x = x0 + j * cw
            key = (sig, kind, task)
            if key not in top1:
                ax.add_patch(
                    Rectangle(
                        (x + 0.4, y + 0.4),
                        cw - 0.8,
                        ch - 0.8,
                        fc="white",
                        ec=GRID,
                        lw=0.6,
                        hatch="////",
                    )
                )
                ax.text(
                    x + cw / 2,
                    y + ch / 2,
                    "not used",
                    ha="center",
                    va="center",
                    fontsize=5.8,
                    color=INK2,
                    bbox={"fc": "white", "ec": "none", "pad": 0.6},
                )
                continue
            v = top1[key]
            ax.add_patch(
                Rectangle(
                    (x + 0.4, y + 0.4),
                    cw - 0.8,
                    ch - 0.8,
                    fc=SEQ(v),
                    ec="white",
                    lw=0.6,
                )
            )
            ax.text(
                x + cw / 2,
                y + ch / 2,
                f"{100 * v:.0f} %",
                ha="center",
                va="center",
                fontsize=6.8,
                color="white" if v > 0.55 else INK,
                fontweight="bold",
            )
    arrow(ax, 27.6, 19.5, 31.2, 19.5)

    # fusion
    xf = x0 + 4 * cw + 3
    arrow(ax, x0 + 4 * cw + 0.4, y0 + 1.5 * ch, xf + 1, y0 + 1.5 * ch)
    box(
        ax,
        xf + 1,
        21,
        22,
        9,
        "z-score each judge's\nscores per probe,\nthen plain average",
        fc="#eef7f4",
        ec=TEAL,
    )
    box(
        ax,
        xf + 1,
        8,
        22,
        9,
        "Rank the day-1\npeople; best score\nbelow τ: 'not enrolled'",
        fc="#eef7f4",
        ec=TEAL,
    )
    arrow(ax, xf + 12, 21, xf + 12, 17.2)
    ax.text(
        xf + 12,
        38.2,
        "Output",
        ha="center",
        va="top",
        fontsize=6.5,
        fontweight="bold",
        color=INK,
    )
    f = n["final"]
    ax.text(
        xf + 12,
        4.4,
        f"rank-1 {100 * f['top1']:.1f} %, rank-5 {100 * f['top5']:.1f} %",
        ha="center",
        va="center",
        fontsize=6.3,
        color=TEAL,
        fontweight="bold",
    )
    ax.text(
        xf + 12,
        1.6,
        "absent person: AUC 0.97",
        ha="center",
        va="center",
        fontsize=6,
        color=INK2,
    )
    save(fig, "fig1")


# -- figure 2: the judges miss different people ----------------------------------
def name(j: tuple) -> str:
    sig, kind, task = j
    return f"{kind}, {sig if sig == 'EEG' else sig.lower()} ({task})"


def fig2(n: dict) -> None:
    rows = np.array(n["correct"], bool)
    fused_ok = np.array(n["fused_correct"], bool)
    acc = rows.mean(1)
    order = np.argsort(-acc)
    M = np.vstack([rows[order], fused_ok]).astype(float)
    cols = np.lexsort((-fused_ok.astype(int), -M[:-1].sum(0)))
    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(FULL, 2.15),
        gridspec_kw={"width_ratios": [2.6, 1], "wspace": 0.62},
    )
    cmap = LinearSegmentedColormap.from_list("ok", [ORANGE, "#e9eef2"])
    ax.imshow(
        M[:, cols], aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest"
    )
    ax.axhline(len(rows) - 0.5, color="white", lw=2.5)
    labels = [name(JUDGES[i]) for i in order] + ["Average of the 11"]
    ax.set_yticks(range(len(labels)), labels)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])
    ax.set_xlabel(
        f"the {M.shape[1]} test people, sorted by number of judges that find them"
    )
    ax.set_title(
        "(a) Wrong first choice (orange) per judge and per test person", loc="left"
    )
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)

    vals = list(acc[order]) + [fused_ok.mean()]
    y = np.arange(len(vals))[::-1]
    colors = [GRAY] * len(rows) + [TEAL]
    bx.barh(y, np.array(vals) * 100, color=colors, height=0.68)
    for yi, vi in zip(y, vals):
        bx.text(
            vi * 100 + 1.5, yi, f"{100 * vi:.0f}", va="center", fontsize=6, color=INK
        )
    bx.set_yticks(y, labels)
    bx.get_yticklabels()[-1].set_fontweight("bold")
    bx.tick_params(axis="y", length=0)
    bx.axvline(100 / 42.5, color=INK2, lw=0.6, ls=":")
    bx.set_xlim(0, 108)
    bx.set_xticks([0, 25, 50, 75, 100])
    bx.set_xlabel("rank-1 on test (%)")
    bx.set_title("(b) Each judge alone vs average", loc="left")
    bx.spines["left"].set_visible(False)
    save(fig, "fig2")


# -- figure 3: results ------------------------------------------------------------
def fig3(n: dict) -> None:
    fig, (ax, bx, cx) = plt.subplots(
        1,
        3,
        figsize=(FULL, 2.2),
        gridspec_kw={"width_ratios": [1.25, 1, 1], "wspace": 0.42},
    )

    # (a) every method on the same protocol
    rows = [
        ("Chance", 0.024, 0.120),
        ("Covariances", n["b2_tangent_fb_ec"]["top1"], n["b2_tangent_fb_ec"]["top5"]),
        ("Spectra", n["b1_abs_ec+eo"]["top1"], n["b1_abs_ec+eo"]["top5"]),
        (
            "Age + sex (control)",
            n["control_demographics"]["top1"],
            n["control_demographics"]["top5"],
        ),
        ("LDA, EEG", n["b3_lda_eeg"]["top1"], n["b3_lda_eeg"]["top5"]),
        ("LDA, all signals", n["b3_lda_all"]["top1"], n["b3_lda_all"]["top5"]),
        (
            "3 networks",
            n["nets3_one_training"]["top1"],
            n["nets3_one_training"]["top5"],
        ),
        (
            "5 judges (rest)",
            n["all5_one_training"]["top1"],
            n["all5_one_training"]["top5"],
        ),
        ("+ 10 trainings", n["all5_ens10"]["top1"], n["all5_ens10"]["top5"]),
        ("11 judges (final)", n["final"]["top1"], n["final"]["top5"]),
    ]
    y = np.arange(len(rows))[::-1]
    r1 = np.array([r[1] for r in rows]) * 100
    r5 = np.array([r[2] for r in rows]) * 100
    c1 = [GRAY] * 6 + [TEAL] * 4
    ax.barh(y, r5, color="#e3e7ea", height=0.72, label="rank-5")
    ax.barh(y, r1, color=c1, height=0.72, label="rank-1")
    for yi, v in zip(y, r1):
        ax.text(
            v + 1.5 if v < 85 else v - 1.5,
            yi,
            f"{v:.1f}",
            va="center",
            ha="left" if v < 85 else "right",
            fontsize=5.8,
            color=INK if v < 85 else "white",
        )
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("day 1 → day 2 identification (%)")
    ax.set_title("(a) Same test for every method", loc="left")
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper right", handlelength=1, borderaxespad=0.1)

    # (b) gallery size
    def curve(g):
        pts = sorted(g.values(), key=lambda p: p["n"])
        return [p["n"] for p in pts], [100 * p["top1"] for p in pts]

    for key, lab, col, ls in (
        ("final_gallery", "11 judges", TEAL, "-"),
        ("b3_lda_all", "LDA, all signals", INK2, "-"),
        ("b1_abs_ec+eo", "Spectra", GRAY, "--"),
        ("control_demographics", "Age + sex", ORANGE, "-"),
    ):
        g = n[key] if key == "final_gallery" else n[key]["gallery"]
        xs, ys = curve(g)
        bx.plot(xs, ys, color=col, ls=ls, lw=1.2, marker="o", ms=2.2, label=lab)
    xs = np.linspace(2, 40, 50)
    bx.plot(xs, 100 / xs, color=INK2, lw=0.7, ls=":", label="Chance")
    bx.set_xscale("log")
    bx.set_xticks([2, 5, 10, 20, 40], ["2", "5", "10", "20", "40"])
    bx.minorticks_off()
    bx.set_ylim(0, 102)
    bx.set_xlabel("people in the day-1 gallery")
    bx.set_ylabel("rank-1 (%)")
    bx.set_title("(b) Larger galleries", loc="left")
    bx.legend(loc="lower left", handlelength=1.6)

    # (c) open set
    p, a = np.array(n["open_present"]), np.array(n["open_absent"])
    edges = np.linspace(min(p.min(), a.min()), max(p.max(), a.max()), 30)
    cx.hist(a, edges, color=ORANGE, alpha=0.75, label="not enrolled")
    cx.hist(p, edges, color=TEAL, alpha=0.75, label="enrolled")
    cx.axvline(1.77, ymax=0.78, color=INK, lw=0.8, ls="--")
    cx.set_ylim(0, 44)
    cx.text(1.77, 35, "τ", fontsize=7, ha="center", va="bottom", color=INK)
    cx.set_xlabel("best fused score (z)")
    cx.set_ylabel("test probes")
    cx.set_title("(c) Is the person enrolled?", loc="left")
    cx.legend(loc="upper left", handlelength=1, borderaxespad=0.2)
    save(fig, "fig3")


def save(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", OUT / f"{stem}.png")


def main() -> None:
    data, slots = final_slots()
    n = numbers(data, slots)
    OUT.mkdir(parents=True, exist_ok=True)
    keep = {
        k: v
        for k, v in n.items()
        if k not in ("open_present", "open_absent", "correct", "fused_correct")
    }
    (OUT / "numbers.json").write_text(json.dumps(keep, indent=1))
    fig1(n)
    fig2(n)
    fig3(n)


if __name__ == "__main__":
    main()
