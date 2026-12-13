"""Diagram of the three contrastive networks of the final model (slides).

    python scripts/reid_network_diagram.py   # -> results/figures/slides/13_networks_en.png

Pure schematic: sizes and layers are those of ``reid.final.encoders`` and
``reid.final.crops`` (default settings, used by every final member); the small
signal icons are drawn, not data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from reid.config import RESULTS

OUT = RESULTS / "figures" / "slides"
INK, INK2 = "#0b0b0b", "#52514e"
DECK, DECK_DARK = "#339c87", "#1f6b5c"
INPUT_BG, STEP_BG, CORE_BG = "#f1f0ec", "#dff4ef", DECK

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "text.color": INK})

ROWS = [
    {
        "title": "EEG network",
        "sub": "spectral transformer  ·  81k parameters",
        "icon": "eeg",
        "input": ("4-s crop", "62 electrodes × 512 samples\n(128 Hz)"),
        "steps": [
            (
                "step",
                "Spectrum per electrode",
                "1–45 Hz + total power\n= 1 token (90 values)\n62 tokens",
            ),
            ("step", "Linear → 64", "+ learned electrode\nembedding"),
            (
                "core",
                "Transformer × 2",
                "4 heads, dim 64\nattention across electrodes\n10% electrodes masked",
            ),
            ("step", "Mean over electrodes", "→ Linear → 64"),
        ],
        "pool": "session = mean\nof all its crops",
    },
    {
        "title": "Heartbeat network",
        "sub": "beat CNN  ·  87k parameters",
        "icon": "ecg",
        "input": (
            "16 consecutive beats",
            "128 points per beat\n(−250 to +450 ms around R)",
        ),
        "steps": [
            (
                "core",
                "CNN on each beat",
                "3 × [Conv1d → BatchNorm\n→ GELU → MaxPool]\n16 → 32 → 64 channels",
            ),
            ("step", "Linear → 64", "one vector per beat"),
            ("step", "Mean over 16 beats", ""),
            ("step", "MLP", "64 → 64 → 64"),
        ],
        "pool": "session = mean\nof all its crops",
    },
    {
        "title": "Breathing network",
        "sub": "1-D CNN  ·  73k parameters",
        "icon": "resp",
        "input": ("20-s window", "breathing belt, 25 Hz\n(500 samples)"),
        "steps": [
            (
                "core",
                "CNN on the wave",
                "4 × [Conv1d (k = 9) → BatchNorm\n→ GELU → MaxPool]\n16 → 32 → 64 → 64 channels",
            ),
            ("step", "Mean + max over time", "→ 128 values"),
            ("step", "MLP", "128 → 64 → 64"),
        ],
        "pool": "session = mean\nof all its crops",
    },
]


def box(ax, x, y, w, h, kind, head, body=""):
    face = {"input": INPUT_BG, "step": STEP_BG, "core": CORE_BG, "out": INK}[kind]
    edge = {"input": "#c9c8c2", "step": "#9fd8cb", "core": DECK_DARK, "out": INK}[kind]
    ax.add_patch(
        FancyBboxPatch(
            (x, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.9",
            fc=face,
            ec=edge,
            lw=1.2,
        )
    )
    light = kind in ("core", "out")
    if body:
        ax.text(
            x + w / 2,
            y + h / 2 - 1.8,
            head,
            ha="center",
            va="top",
            fontsize=11.5,
            weight="bold",
            color="white" if light else INK,
        )
        ax.text(
            x + w / 2,
            y + h / 2 - 5.6,
            body,
            ha="center",
            va="top",
            fontsize=9.6,
            linespacing=1.3,
            color="white" if light else INK2,
        )
    else:
        ax.text(
            x + w / 2,
            y,
            head,
            ha="center",
            va="center",
            fontsize=11.5,
            weight="bold",
            color="white" if light else INK,
        )


def arrow(ax, x0, x1, y):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y), (x1, y), arrowstyle="-|>", mutation_scale=13, lw=1.6, color=DECK
        )
    )


def icon(ax, kind, x, y, w, h):
    """Small drawn signal (schematic, not data) inside the input box."""
    t = np.linspace(0, 1, 400)
    if kind == "eeg":
        rng = np.random.default_rng(3)
        for k in range(4):
            sig = (
                np.sin(2 * np.pi * (9 + k) * t + k) * 0.5
                + 0.5 * rng.standard_normal(400).cumsum() / 12
            )
            sig = (sig - sig.mean()) / (np.ptp(sig) + 1e-9)
            ax.plot(
                x + t * w,
                y + h * (0.38 - k * 0.25) + sig * h * 0.2,
                color=DECK_DARK,
                lw=0.8,
            )
    elif kind == "ecg":
        beat = lambda u: (
            0.12 * np.exp(-(((u - 0.2) / 0.04) ** 2))
            + np.exp(-(((u - 0.35) / 0.012) ** 2))
            - 0.25 * np.exp(-(((u - 0.38) / 0.015) ** 2))
            + 0.3 * np.exp(-(((u - 0.65) / 0.06) ** 2))
        )
        u = (t * 4) % 1
        ax.plot(x + t * w, y - h * 0.3 + beat(u) * h * 0.7, color=DECK_DARK, lw=1)
    else:
        sig = np.sin(2 * np.pi * 3 * t) + 0.25 * np.sin(2 * np.pi * 6 * t + 1)
        ax.plot(x + t * w, y + sig * h * 0.3, color=DECK_DARK, lw=1.3)


def main() -> None:
    fig, ax = plt.subplots(figsize=(17, 8.6))
    ax.set_xlim(0, 170)
    ax.set_ylim(-9, 93)
    ax.axis("off")

    row_y = [76, 45, 14]
    in_w, gap, out_w, h = 24, 3.2, 13, 20
    out_x = 170 - 15 - out_w  # same column for the three embeddings
    for spec, y in zip(ROWS, row_y, strict=True):
        top = y + h / 2
        ax.text(0, top + 2, spec["title"], fontsize=15, weight="bold", va="bottom")
        ax.text(30, top + 2.2, spec["sub"], fontsize=11.5, color=INK2, va="bottom")
        # input box with icon
        box(ax, 0, y, in_w, h, "input", "", "")
        ax.text(
            in_w / 2,
            top - 1.8,
            spec["input"][0],
            ha="center",
            va="top",
            fontsize=11.5,
            weight="bold",
        )
        icon(ax, spec["icon"], 2.5, y + 0.3, in_w - 5, 7)
        ax.text(
            in_w / 2,
            y - h / 2 + 1.2,
            spec["input"][1],
            ha="center",
            va="bottom",
            fontsize=9.6,
            color=INK2,
            linespacing=1.3,
        )
        steps = spec["steps"]
        width = (out_x - in_w - gap * (len(steps) + 1)) / len(steps)
        x = in_w
        for kind, head, body in steps:
            arrow(ax, x + 0.3, x + gap - 0.3, y)
            x += gap
            box(ax, x, y, width, h, kind, head, body)
            x += width
        arrow(ax, x + 0.3, x + gap - 0.3, y)
        box(ax, out_x, y, out_w, h, "out", "64-d\nembedding")
        ax.text(
            out_x + out_w + 1.5,
            y,
            spec["pool"],
            fontsize=9.6,
            color=INK2,
            va="center",
            linespacing=1.3,
        )

    ax.text(
        85,
        -7,
        "All three  ·  trained from scratch  ·  supervised contrastive loss: positive = same person "
        "on the other day  ·  AdamW  ·  score = cosine",
        ha="center",
        fontsize=11.5,
        color=INK2,
    )
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "13_networks_en.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
