"""Combine all reranking results into one table and two charts.

    python examples/retrieval/search/combine_rerank_results.py
    python examples/retrieval/search/combine_rerank_results.py --exclude patents-to-patents-200

Run it from the folder where the 'results' folder is (usually the repo root). It reads every
results/compare_reranking/<dataset>__<model>__<method>__metrics.json and writes:

  rerank_summary.xlsx         sheet "all": one row per dataset, model and method, with the four metrics;
                              one sheet per metric: dense, rerank50 and the change (needs openpyxl)
  rerank_summary_long.csv     the same as sheet "all"
  rerank_summary_wide.csv     one row per dataset and model, all four metrics side by side
  rerank_change_ndcg10.png    change in NDCG@10 from reranking, per dataset and model
  rerank_change_4metrics.png  the same for all four metrics

Options: --folder (default results/compare_reranking), --out (default rerank_summary),
--exclude (dataset names to leave out, separated by commas, e.g. a quick test run).
"""
import argparse
import glob
import json
import os

import pandas as pd

METRICS = ["NDCG@10", "MAP@10", "Recall@10", "P@10"]
METHODS = ["dense", "rerank50"]

# Order and display names; "paecter-validation-5000" is shown as "Patents validation (5000)"
DATASETS = {
    "patents-to-patents": "Patents test",
    "patents-to-publications": "Patents to papers",
    "paecter-validation": "Patents validation",
    "scifact": "SciFact",
    "nfcorpus": "NFCorpus",
    "arguana": "ArguAna",
    "scidocs": "SCIDOCS",
    "fiqa": "FiQA",
    "trec-covid": "TREC-COVID",
    "webis-touche2020": "Touché-2020",
}
MODELS = {
    "all-MiniLM-L6-v2": "MiniLM",
    "bge-small-en": "bge-small-en",
    "paecter": "PaECTER",
    "pat_specter": "Pat-SPECTER",
    "bge-m3": "BGE-M3",
}
# Colour per model, in the order of MODELS (checked for colour-blind separation).
# A model keeps its colour even when another model is missing from the results.
MODEL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"


def dataset_position(name):
    for i, base in enumerate(DATASETS):
        if name == base or name.startswith(base + "-"):
            return i
    return len(DATASETS)


def dataset_label(name):
    for base, label in DATASETS.items():
        if name == base:
            return label
        if name.startswith(base + "-"):  # e.g. paecter-validation-5000-seed42 -> (5000, seed 42)
            return f"{label} ({name[len(base) + 1:].replace('-seed', ', seed ')})"
    return name


def chart_label(name):
    """Dataset name for the x axis, wrapped so neighbouring names don't collide."""
    label = dataset_label(name).replace("Patents ", "Patents\n").replace(" (", "\n(")
    parts = [p.replace("-", "-\n", 1) if len(p) > 9 and "-" in p else p for p in label.split("\n")]
    return "\n".join(parts)


def model_position(name):
    return list(MODELS).index(name) if name in MODELS else len(MODELS)


def read_results(folder, exclude):
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "*__metrics.json"))):
        parts = os.path.basename(path)[: -len("__metrics.json")].split("__")
        if len(parts) != 3:
            print(f"skipped (unexpected file name): {path}")
            continue
        dataset, model, method = parts
        if dataset in exclude:
            continue
        with open(path, encoding="utf-8") as f:
            saved = json.load(f)
        values = {}
        for group in saved.values():  # ndcg, map, recall, precision
            values.update(group)
        rows.append({"dataset": dataset, "model": model, "method": method,
                     **{metric: values.get(metric) for metric in METRICS}})
    if not rows:
        raise SystemExit(f"No *__metrics.json files in {folder}. Run this from the repo root.")
    table = pd.DataFrame(rows)
    table["_d"] = table["dataset"].map(dataset_position)
    table["_m"] = table["model"].map(model_position)
    table["_t"] = table["method"].map(lambda m: METHODS.index(m) if m in METHODS else len(METHODS))
    table = table.sort_values(["_d", "dataset", "_m", "model", "_t"]).drop(columns=["_d", "_m", "_t"])
    return table.reset_index(drop=True)


def change_table(long, metric):
    """Rows: dataset and model. Columns: dense, rerank50 and the change (rerank50 - dense)."""
    wide = long.pivot(index=["dataset", "model"], columns="method", values=metric)
    wide = wide.reindex(columns=[m for m in METHODS if m in wide.columns])
    if set(METHODS) <= set(wide.columns):
        wide["change"] = wide["rerank50"] - wide["dense"]
    order = long[["dataset", "model"]].drop_duplicates()
    return wide.reindex(pd.MultiIndex.from_frame(order))


def with_labels(frame):
    """Readable dataset and model names, for the files people open."""
    frame = frame.reset_index() if isinstance(frame.index, pd.MultiIndex) else frame.copy()
    frame["dataset"] = frame["dataset"].map(dataset_label)
    frame["model"] = frame["model"].map(lambda m: MODELS.get(m, m))
    return frame


def save_tables(long, out):
    changes = {metric: change_table(long, metric) for metric in METRICS}

    long_out = with_labels(long).round(4)
    long_out.to_csv(f"{out}_long.csv", index=False)

    wide = pd.concat(changes, axis=1)  # columns: (metric, dense / rerank50 / change)
    wide.columns = [f"{metric} {column}" for metric, column in wide.columns]
    wide_out = with_labels(wide).round(4)
    wide_out.to_csv(f"{out}_wide.csv", index=False)

    try:
        with pd.ExcelWriter(f"{out}.xlsx", engine="openpyxl") as writer:
            long_out.to_excel(writer, sheet_name="all", index=False)
            for metric, table in changes.items():
                with_labels(table).round(4).to_excel(writer, sheet_name=metric, index=False)
            for sheet in writer.sheets.values():
                for column in sheet.columns:
                    width = max(len(str(cell.value)) for cell in column if cell.value is not None)
                    sheet.column_dimensions[column[0].column_letter].width = min(max(width + 2, 10), 32)
                sheet.freeze_panes = "C2"
        print(f"Saved {out}.xlsx")
    except ImportError:
        print("No Excel file: openpyxl is not installed (pip install openpyxl). The CSV files have the same data.")
    print(f"Saved {out}_long.csv and {out}_wide.csv")
    return changes


def draw_change(ax, change, metric, legend=True, title=True):
    """Grouped bars: one group per dataset, one bar per model, height = rerank50 - dense."""
    import numpy as np

    datasets = list(dict.fromkeys(change.index.get_level_values("dataset")))
    models = sorted(set(change.index.get_level_values("model")), key=model_position)
    x = np.arange(len(datasets))
    group_px = ax.get_window_extent().width / max(len(datasets), 1)
    width = min(0.8 / len(models), 24 / group_px)  # bars at most about 24 px wide
    for i, model in enumerate(models):
        heights = [change["change"].get((d, model), np.nan) for d in datasets]
        offset = (i - (len(models) - 1) / 2) * width
        ax.bar(x + offset, heights, width, color=MODEL_COLORS[model_position(model) % len(MODEL_COLORS)],
               edgecolor=SURFACE, linewidth=1, label=MODELS.get(model, model), zorder=3)
    ax.axhline(0, color=TEXT_2, linewidth=0.9, zorder=4)
    ax.set_xticks(x, [chart_label(d) for d in datasets], color=TEXT, fontsize=9)
    ax.set_xlim(-0.6, len(datasets) - 0.4)
    ax.set_ylabel(f"Change in {metric}", color=TEXT_2, fontsize=9)
    if title:
        ax.set_title(metric, loc="left", color=TEXT, fontsize=11, fontweight="bold", pad=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", colors=TEXT_2, labelsize=8)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_facecolor(SURFACE)
    if legend:
        ax.legend(frameon=False, ncol=len(models), loc="upper left", bbox_to_anchor=(0, 1.13),
                  fontsize=9, labelcolor=TEXT, handlelength=1.2)


def save_charts(changes):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("No charts: matplotlib is not installed (pip install matplotlib).")
        return
    if "change" not in changes[METRICS[0]].columns:
        print("No charts: the results need both dense and rerank50.")
        return

    subtitle = ("Above zero: reranking the top 50 with the model's token vectors (MaxSim) "
                "beat its single vector. Values: rerank50 - dense.")

    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=150, facecolor=SURFACE)
    fig.subplots_adjust(top=0.78, bottom=0.17, left=0.07, right=0.98)
    fig.canvas.draw()
    draw_change(ax, changes["NDCG@10"], "NDCG@10", title=False)
    fig.text(0.07, 0.95, "MaxSim reranking: change in NDCG@10", color=TEXT, fontsize=14, fontweight="bold")
    fig.text(0.07, 0.905, subtitle, color=TEXT_2, fontsize=9.5)
    fig.savefig("rerank_change_ndcg10.png", facecolor=SURFACE)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=150, facecolor=SURFACE)
    fig.subplots_adjust(top=0.84, bottom=0.09, left=0.06, right=0.985, hspace=0.55, wspace=0.12)
    fig.canvas.draw()
    for i, (ax, metric) in enumerate(zip(axes.flat, METRICS)):
        draw_change(ax, changes[metric], metric, legend=False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=len(labels), loc="upper left",
               bbox_to_anchor=(0.055, 0.925), fontsize=10, labelcolor=TEXT, handlelength=1.2)
    fig.text(0.06, 0.97, "MaxSim reranking: change in all four metrics", color=TEXT, fontsize=14, fontweight="bold")
    fig.text(0.06, 0.945, subtitle, color=TEXT_2, fontsize=9.5)
    fig.savefig("rerank_change_4metrics.png", facecolor=SURFACE)
    plt.close(fig)
    print("Saved rerank_change_ndcg10.png and rerank_change_4metrics.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", default=os.path.join("results", "compare_reranking"))
    parser.add_argument("--out", default="rerank_summary")
    parser.add_argument("--exclude", default="", help="dataset names to leave out, separated by commas")
    args = parser.parse_args()
    exclude = {name.strip() for name in args.exclude.split(",") if name.strip()}

    long = read_results(args.folder, exclude)
    changes = save_tables(long, args.out)
    print("\nNDCG@10:")
    print(with_labels(changes["NDCG@10"]).round(4).to_string(index=False))
    save_charts(changes)


if __name__ == "__main__":
    main()
