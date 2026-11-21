"""Figure 3: ground-truth crop map (A) and prediction-correctness map (B).

Uses ONLY real data:
    - field polygons:  geometry_2023/2023_test_fields.shp   (CatCrops, EPSG:32631)
    - predictions:     <runs>/<run>_seed<k>/predictions/2023_<date>.csv.gz

Fields are joined on shapefile `ID` == prediction `field_id`. Any field without a
prediction is drawn grey and counted in the summary; nothing is dropped silently.

Usage (from the project root, venv active):
    python experiments/visualize_field_maps.py
    python experiments/visualize_field_maps.py --date 01Mar --run D_full --seed 0
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

N_CLASSES = 18
GREY = "#B0B0B0"
STATUS_COLORS = {"Correct": "#2E8B57", "Incorrect": "#C0392B", "Missing / unmatched": GREY}
# 18 colours, most distinct first, no grey (grey is reserved for unmatched fields).
# The most frequent classes get the first (most distinct) colours.
PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94", "#f7b6d2", "#9edae5", "#dbdb8d",
]
MONTHS = {"01Mar": "1 March 2023", "01Jun": "1 June 2023", "01Sep": "1 September 2023", "01Dec": "1 December 2023"}


def load_names(path: Path, lang: str):
    names = {}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        names = {int(k): v[lang] for k, v in data["classes"].items()}
    else:
        print(f"WARNING: {path} not found. Legend will say 'Class 0' ... 'Class 17'.")
    return {k: names.get(k, f"Class {k}") for k in range(N_CLASSES)}


def style_map(ax, bounds):
    minx, miny, maxx, maxy = bounds
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    km = FuncFormatter(lambda v, _: f"{v / 1000:.0f}")
    ax.xaxis.set_major_formatter(km)
    ax.yaxis.set_major_formatter(km)
    ax.tick_params(labelsize=8)
    ax.set_xlabel("Easting (km, UTM zone 31N, EPSG:32631)", fontsize=9)
    ax.set_ylabel("Northing (km)", fontsize=9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geom", default="geometry_2023/2023_test_fields.shp")
    ap.add_argument("--runs", default="runs_v2/runs_v2")
    ap.add_argument("--run", default="D_full")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--date", default="01Dec", choices=list(MONTHS))
    ap.add_argument("--names", default="experiments/class_names.json")
    ap.add_argument("--lang", default="en", choices=["en", "ca"], help="legend language")
    ap.add_argument("--out", default="experiments/figures")
    args = ap.parse_args()

    pred_path = Path(args.runs) / f"{args.run}_seed{args.seed}" / "predictions" / f"2023_{args.date}.csv.gz"
    print(f"Geometry:    {args.geom}")
    print(f"Predictions: {pred_path}")

    geom = gpd.read_file(args.geom)
    pred = pd.read_csv(pred_path, usecols=["field_id", "y_true", "y_pred"])
    if geom["ID"].duplicated().any() or pred["field_id"].duplicated().any():
        raise ValueError("Duplicate field IDs found; fix before plotting.")

    ids_g, ids_p = set(geom["ID"]), set(pred["field_id"])
    print(f"Fields in shapefile: {len(ids_g):,} | in predictions: {len(ids_p):,} | "
          f"matched: {len(ids_g & ids_p):,} | only shapefile: {len(ids_g - ids_p):,} | "
          f"only predictions: {len(ids_p - ids_g):,}")

    gdf = geom[["ID", "crop_code", "geometry"]].merge(
        pred, left_on="ID", right_on="field_id", how="left", validate="one_to_one")
    if len(gdf) != len(geom):
        raise ValueError("Join changed the number of fields (duplicates introduced).")
    gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs=geom.crs)

    has_pred = gdf["y_pred"].notna()
    gdf["status"] = np.where(~has_pred, "Missing / unmatched",
                             np.where(gdf["y_true"] == gdf["y_pred"], "Correct", "Incorrect"))

    n_codes = gdf[has_pred].groupby("crop_code")["y_true"].nunique()
    print(f"crop_code values that map to more than one model class: {int((n_codes > 1).sum())} (expected 0)")

    names = load_names(Path(args.names), args.lang)
    counts_true = gdf["y_true"].value_counts()
    order = sorted(range(N_CLASSES), key=lambda k: -int(counts_true.get(k, 0)))  # most frequent first
    class_colors = {k: PALETTE[i] for i, k in enumerate(order)}  # one fixed colour per class
    colors_a = [class_colors[int(v)] if pd.notna(v) else GREY for v in gdf["y_true"]]
    colors_b = [STATUS_COLORS[s] for s in gdf["status"]]

    bounds = gdf.total_bounds  # identical extent for both maps
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.5, 8))
    # rasterized: keeps the PDF small (137k polygons); axes, text and legends stay vector
    gdf.plot(ax=ax_a, color=colors_a, linewidth=0, rasterized=True)
    gdf.plot(ax=ax_b, color=colors_b, linewidth=0, rasterized=True)
    style_map(ax_a, bounds)
    style_map(ax_b, bounds)
    ax_a.set_title("(a) Ground-truth crop class", fontsize=11)
    ax_b.set_title(f"(b) Prediction correctness ({args.run}, seed {args.seed}, {MONTHS[args.date]})", fontsize=11)

    handles_a = [Patch(facecolor=class_colors[k], label=f"{names[k]} ({int(counts_true.get(k, 0)):,})")
                 for k in order if counts_true.get(k, 0) > 0]
    if (~has_pred).any():
        handles_a.append(Patch(facecolor=GREY, label="No ground truth / unmatched"))
    ax_a.legend(handles=handles_a, loc="upper center", bbox_to_anchor=(0.5, -0.14),
                ncol=3, fontsize=7, frameon=False, title="Class (number of fields)", title_fontsize=8)

    counts_s = gdf["status"].value_counts()
    handles_b = [Patch(facecolor=c, label=f"{s} ({int(counts_s.get(s, 0)):,})")
                 for s, c in STATUS_COLORS.items() if counts_s.get(s, 0) > 0]
    ax_b.legend(handles=handles_b, loc="upper center", bbox_to_anchor=(0.5, -0.14),
                ncol=3, fontsize=8, frameon=False)

    fig.suptitle("Spatial Distribution of Ground-Truth Crop Classes and Classification Performance",
                 fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.955))  # keep the top strip free for the main title

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "figure_3_crop_distribution.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "figure_3_crop_distribution.pdf", bbox_inches="tight")
    plt.close(fig)

    n_cor, n_inc = int(counts_s.get("Correct", 0)), int(counts_s.get("Incorrect", 0))
    summary = [
        f"Run: {args.run}, seed {args.seed}, date: {MONTHS[args.date]}",
        f"Geometry file: {args.geom} (CRS {geom.crs})",
        f"Prediction file: {pred_path}",
        f"Fields in shapefile: {len(ids_g):,}",
        f"Fields in prediction file: {len(ids_p):,}",
        f"Matched: {len(ids_g & ids_p):,}",
        f"In shapefile only (grey): {len(ids_g - ids_p):,}",
        f"In predictions only (not drawn): {len(ids_p - ids_g):,}",
        f"Correct: {n_cor:,} | Incorrect: {n_inc:,} | accuracy on matched: {n_cor / max(n_cor + n_inc, 1):.4f}",
        "Maps use the same extent and the same field set; polygons are rasterized in the PDF.",
    ]
    (out / f"figure_3_summary_{args.run}_seed{args.seed}_{args.date}.txt").write_text("\n".join(summary), encoding="utf-8")
    print("\n".join(summary))
    print(f"Saved figure_3_crop_distribution.png and .pdf in {out}")


if __name__ == "__main__":
    main()
