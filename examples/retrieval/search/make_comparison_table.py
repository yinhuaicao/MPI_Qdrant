"""Turn comparison_summary.csv into one comparison table.

    python make_comparison_table.py                     # NDCG@10, the article's metric
    python make_comparison_table.py --metric Recall@10
    python make_comparison_table.py --metric seconds
    python make_comparison_table.py --sep ";"           # if Excel puts everything in one column

Columns:
  dense               pooled vector only (from compare_exact; from compare_reranking if missing)
  maxsim_all          MaxSim over all documents (compare_exact)
  rerank50            dense top 50, reranked with MaxSim (compare_reranking)
  sparse              BM25 or SPLADE (compare_exact)
  maxsim_all - dense  what full late interaction adds to the pooled vector
  rerank50 - dense    what reranking adds to the pooled vector
Printed per dataset and saved as comparison_table_<metric>.csv.
"""
import argparse
import os
import re

import pandas as pd

DATASET_ORDER = ["patents-to-patents", "patents-to-publications", "paecter-validation", "scifact", "nfcorpus", "arguana", "scidocs", "fiqa", "trec-covid", "webis-touche2020"]
MODEL_ORDER = ["all-MiniLM-L6-v2", "bge-small-en", "paecter", "pat_specter", "bge-m3",
               "colbertv2.0", "splade-pp-en-v1", "bm25"]
FIXED_COLUMNS = ["time", "script", "dataset", "model", "method"]


def position(value, order):
    """Place in the order list; "paecter-validation-5000" sorts with "paecter-validation"."""
    for i, name in enumerate(order):
        if value == name or value.startswith(name + "-"):
            return i
    return len(order)


def number(value):
    """The value as a float, or None if it is empty."""
    if value is None or value == "" or pd.isna(value):
        return None
    return float(value)


def difference(a, b):
    return None if a is None or b is None else a - b


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metric", default="NDCG@10")
    parser.add_argument("--csv", default="comparison_summary.csv")
    parser.add_argument("--sep", default=",", help="separator of the output CSV")
    args = parser.parse_args()
    metric = args.metric

    if not os.path.exists(args.csv):
        raise SystemExit(f"No {args.csv} in this folder. Run this from the folder where you ran "
                         "compare_exact.py / compare_reranking.py (usually the repo root).")
    df = pd.read_csv(args.csv)
    if metric not in df.columns:
        choices = ", ".join(c for c in df.columns if c not in FIXED_COLUMNS)
        raise SystemExit(f"Unknown metric '{metric}'. Choose one of: {choices}")

    # Keep only the latest run of each setup
    df = df.sort_values("time", kind="stable")
    df = df.drop_duplicates(["script", "dataset", "model", "method"], keep="last")

    # (dataset, model) -> {(script family, method): value}
    cells = {}
    for record in df.to_dict("records"):
        family = "rerank" if "rerank" in str(record["script"]) else "exact"
        key = (record["dataset"], record["model"])
        cells.setdefault(key, {})[(family, record["method"])] = number(record[metric])

    rows, dense_pairs = [], []
    for (dataset, model), cell in cells.items():
        dense_exact = cell.get(("exact", "dense"))
        dense_rerank = cell.get(("rerank", "dense"))
        if dense_exact is not None and dense_rerank is not None:
            dense_pairs.append(abs(dense_exact - dense_rerank))
        row = {
            "dataset": dataset,
            "model": model,
            "dense": dense_exact if dense_exact is not None else dense_rerank,
            "maxsim_all": cell.get(("exact", "maxsim_all")),
            "rerank50": cell.get(("rerank", "rerank50")),
            "sparse": cell.get(("exact", "sparse")),
        }
        row["maxsim_all - dense"] = difference(row["maxsim_all"], dense_exact)
        row["rerank50 - dense"] = difference(
            row["rerank50"], dense_rerank if dense_rerank is not None else dense_exact
        )
        rows.append(row)

    table = pd.DataFrame(rows)
    table["_d"] = [position(d, DATASET_ORDER) for d in table["dataset"]]
    table["_m"] = [position(m, MODEL_ORDER) for m in table["model"]]
    table = table.sort_values(["_d", "dataset", "_m", "model"]).drop(columns=["_d", "_m"])
    table = table.dropna(axis=1, how="all")  # drop columns with no values at all

    digits = 0 if metric == "seconds" else 4
    value_columns = [c for c in table.columns if c not in ("dataset", "model")]
    formatters = {
        c: (lambda v, s=(" - " in c): "" if pd.isna(v) else (f"{v:+.{digits}f}" if s else f"{v:.{digits}f}"))
        for c in value_columns
    }
    for dataset, block in table.groupby("dataset", sort=False):
        print(f"\n{dataset}   ({metric})")
        print(block.drop(columns="dataset").to_string(index=False, na_rep="", formatters=formatters))

    if dense_pairs:
        print(f"\nCheck: the dense {metric} of the two scripts differs by at most "
              f"{max(dense_pairs):.4f} (it should be about 0).")

    out = "comparison_table_" + re.sub(r"[^A-Za-z0-9._-]+", "_", metric) + ".csv"
    table.to_csv(out, index=False, sep=args.sep, float_format=f"%.{digits}f")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
