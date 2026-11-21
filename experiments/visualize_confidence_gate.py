"""Figure 1 (seasonal prediction confidence) and Figure 2 (rotation-aware gate).

Reads ONLY real per-field prediction files:
    <runs>/<run>_seed<k>/predictions/2023_<date>.csv.gz

Nothing is simulated or reconstructed. Every number in the figures comes from
these CSVs, and a summary CSV with the exact numbers is saved next to them.

Usage (from the project root, venv active):
    python experiments/visualize_confidence_gate.py
    python experiments/visualize_confidence_gate.py --run D_full --seed 0
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window needed, just save files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATES = [("01Mar", "March"), ("01Jun", "June"), ("01Sep", "September"), ("01Dec", "December")]
PROB_COLS = [f"p_{i}" for i in range(18)]
GROUPS = ["same", "changed", "unknown"]
GROUP_LABELS = {"same": "Same crop", "changed": "Changed crop", "unknown": "Unknown"}
GROUP_COLORS = {"same": "#4C78A8", "changed": "#F58518", "unknown": "#9D9D9D"}
CONF_COLORS = {"Correct": "#2E8B57", "Incorrect": "#C0392B"}

REQUIRED = ["field_id", "y_true", "y_pred", "rotation_group", "gate"] + PROB_COLS


def load_date(pred_dir: Path, date_key: str) -> pd.DataFrame:
    path = pred_dir / f"2023_{date_key}.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    if df["field_id"].duplicated().any():
        raise ValueError(f"{path.name} has duplicate field_id values")
    return df


def style_axes(ax):
    ax.grid(axis="y", alpha=0.3, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def boxes(ax, data_list, positions, colors):
    bp = ax.boxplot(
        data_list,
        positions=positions,
        widths=0.6,
        patch_artist=True,
        showfliers=False,  # whiskers = 1.5 IQR; outliers hidden for readability
        medianprops=dict(color="black", linewidth=1.4),
    )
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.8)
    return bp


def save(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.pdf in {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_v2/runs_v2", help="folder containing the <run>_seed<k> folders")
    ap.add_argument("--run", default="D_full", help="config name, e.g. D_full or C_gate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="experiments/figures")
    args = ap.parse_args()

    pred_dir = Path(args.runs) / f"{args.run}_seed{args.seed}" / "predictions"
    out_dir = Path(args.out)
    print(f"Reading predictions from: {pred_dir}")

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})

    frames, summary = {}, []
    for key, label in DATES:
        df = load_date(pred_dir, key)
        df["conf"] = df[PROB_COLS].max(axis=1)
        df["correct"] = df["y_true"] == df["y_pred"]
        agree = (df[PROB_COLS].to_numpy().argmax(axis=1) == df["y_pred"].to_numpy()).mean()
        print(f"{label:<10} fields={len(df):>7}  accuracy={df['correct'].mean():.4f}  "
              f"argmax(p)==y_pred: {agree:.4f}")
        if agree < 0.99:
            print(f"  WARNING: y_pred does not match argmax of p_0..p_17 for {label}. "
                  f"Check class order before using this figure.")
        frames[key] = df

        for status, sub in (("Correct", df[df["correct"]]), ("Incorrect", df[~df["correct"]])):
            summary.append(dict(figure=1, date=label, group=status, n=len(sub),
                                mean=sub["conf"].mean(), median=sub["conf"].median(),
                                q25=sub["conf"].quantile(0.25), q75=sub["conf"].quantile(0.75)))
        for g in GROUPS:
            sub = df[df["rotation_group"] == g]
            if len(sub):
                summary.append(dict(figure=2, date=label, group=g, n=len(sub),
                                    mean=sub["gate"].mean(), median=sub["gate"].median(),
                                    q25=sub["gate"].quantile(0.25), q75=sub["gate"].quantile(0.75)))

    title_tail = f"({args.run}, seed {args.seed}, 2023 test fields)"

    # ---------------- Figure 1: confidence ----------------
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.8), sharey=True)
    for ax, (key, label) in zip(axes, DATES):
        df = frames[key]
        cor = df.loc[df["correct"], "conf"].to_numpy()
        inc = df.loc[~df["correct"], "conf"].to_numpy()
        boxes(ax, [cor, inc], [1, 2], [CONF_COLORS["Correct"], CONF_COLORS["Incorrect"]])
        ax.set_xticks([1, 2])
        ax.set_xticklabels([f"Correct\n(n={len(cor):,})", f"Incorrect\n(n={len(inc):,})"], fontsize=8)
        ax.set_title(label)
        ax.set_ylim(0, 1)
        style_axes(ax)
    axes[0].set_ylabel("Maximum predicted probability")
    fig.suptitle(f"Seasonal Evolution of Prediction Confidence {title_tail}", y=1.02, fontsize=12)
    fig.tight_layout()
    save(fig, out_dir, "figure_1_prediction_confidence")

    # ---------------- Figure 2: gate ----------------
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.8), sharey=True)
    for ax, (key, label) in zip(axes, DATES):
        df = frames[key]
        data, pos, cols, ticks, zero_pos = [], [], [], [], []
        for i, g in enumerate(GROUPS, start=1):
            vals = df.loc[df["rotation_group"] == g, "gate"].to_numpy()
            if len(vals) == 0:
                continue
            if np.all(vals == 0):
                zero_pos.append(i)  # gate is exactly 0 for every field in this group
            data.append(vals)
            pos.append(i)
            cols.append(GROUP_COLORS[g])
            ticks.append(f"{GROUP_LABELS[g]}\n(n={len(vals):,})")
        boxes(ax, data, pos, cols)
        for zp in zero_pos:
            ax.text(zp, 0.05, "gate = 0\nfor all fields", ha="center", va="bottom",
                    fontsize=7, color="#444444")
        ax.set_xticks(pos)
        ax.set_xticklabels(ticks, fontsize=7)
        ax.set_title(label)
        ax.set_ylim(0, 1)
        style_axes(ax)
    axes[0].set_ylabel("Gate value")
    fig.suptitle(f"Temporal Behaviour of the Rotation-Aware Adaptive Gate {title_tail}", y=1.02, fontsize=12)
    fig.tight_layout()
    save(fig, out_dir, "figure_2_rotation_gate")

    # exact numbers behind the figures, for the paper note
    out_dir.mkdir(parents=True, exist_ok=True)
    summ_path = out_dir / f"figure_1_2_summary_{args.run}_seed{args.seed}.csv"
    pd.DataFrame(summary).round(4).to_csv(summ_path, index=False)
    print(f"Saved numbers behind the figures: {summ_path}")


if __name__ == "__main__":
    main()
