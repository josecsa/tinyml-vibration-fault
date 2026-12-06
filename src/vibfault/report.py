"""Results tables and plots, and the generated block in the README."""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

START, END = "<!-- results:start -->", "<!-- results:end -->"


def _pct(m, s=None):
    return f"{100 * m:.2f} %" if s is None or s < 5e-4 else f"{100 * m:.2f} ± {100 * s:.2f} %"


def _size(out: Path) -> str:
    p = out / "firmware_size.txt"
    if not p.exists():
        return ""
    text, data, bss = (int(v) for v in p.read_text().split()[6:9])
    return (
        f"\nCortex-M4F build (`arm-none-eabi-gcc -Os`, engine + model + `main.c`): "
        f"**{(text + data) / 1024:.1f} KB flash, {(data + bss) / 1024:.1f} KB RAM**.\n"
    )


def markdown(res: dict, out: Path) -> str:
    m = res["model"]
    lines = [
        f"{res['dataset']['windows']} windows of 1024 samples (85 ms at 12 kHz), 10 classes. "
        f"Model: MLP {' → '.join(str(a) for a, _ in m['layers'])} → {m['layers'][-1][1]}, "
        f"{m['params']} parameters, {m['weights_int8'] + m['bias_and_requant']} bytes in int8. "
        "Mean ± std over 3 seeds.",
        "",
        "| Protocol | Test windows | Float | int8 | int8, noise-trained |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in res["protocols"]:
        lines.append(
            f"| {r['protocol']} | {r['test_windows']} | {_pct(r['float_mean'], r['float_std'])} "
            f"| {_pct(r['int8_mean'], r['int8_std'])} "
            f"| {_pct(r['int8_aug_mean'], r['int8_aug_std'])} |"
        )
    lines += [
        "",
        "Robustness to sensor noise (white noise added to the 3 hp test windows; "
        "model trained on 0 to 2 hp):",
        "",
        "| SNR | int8 | int8, noise-trained |",
        "|---|---:|---:|",
    ]
    for n in res["noise"]:
        snr = "clean" if n["snr_db"] is None else f"{n['snr_db']} dB"
        lines.append(f"| {snr} | {_pct(n['int8_baseline'])} | {_pct(n['int8_augmented'])} |")
    lines.append(_size(out))
    return "\n".join(lines).rstrip() + "\n"


def plots(res: dict, out: Path) -> None:
    noise = res["noise"]
    x = np.arange(len(noise))
    labels = ["clean" if n["snr_db"] is None else f"{n['snr_db']} dB" for n in noise]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(x, [100 * n["int8_baseline"] for n in noise], "o-", label="int8, clean training")
    ax.plot(x, [100 * n["int8_augmented"] for n in noise], "o-", label="int8, noise-trained")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Signal-to-noise ratio of the test windows")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 102)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "noise_robustness.png", dpi=150)
    plt.close(fig)

    cm = np.array(res["confusion_int8_load3"])
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10), res["classes"], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(10), res["classes"], fontsize=8)
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(
                    j,
                    i,
                    cm[i, j],
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if i == j else "black",
                )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("int8 model on the unseen 3 hp load", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "confusion_int8.png", dpi=150)
    plt.close(fig)


def write(res: dict, out: Path, readme: Path) -> None:
    md = markdown(res, out)
    (out / "results.md").write_text(md)
    plots(res, out)
    if readme.exists():
        text = readme.read_text()
        new = re.sub(
            re.escape(START) + ".*?" + re.escape(END), f"{START}\n{md}{END}", text, flags=re.S
        )
        readme.write_text(new)
