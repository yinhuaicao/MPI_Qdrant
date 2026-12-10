"""Save beir-qdrant results so that different scripts and models can be compared.

Used by compare_exact.py and compare_reranking.py:

    save_result(dataset, model, method, ndcg, _map, recall, precision, results, seconds=...)

Each call adds one row to comparison_summary.csv and writes two JSON files to
results/<script name>/. make_comparison_table.py turns the CSV into a comparison table.

Don't keep comparison_summary.csv open in Excel while a script runs: Windows then
blocks writing. The saver waits and retries for up to 5 minutes.

The four functions of the first version (short_name, append_summary_csv,
save_metrics_json, save_run_json) are still at the end, so scripts using them keep working.
"""
import csv
import json
import os
import re
import time
from datetime import datetime

import __main__

SUMMARY_METRICS = ["NDCG@10", "MAP@10", "Recall@10", "P@10", "Recall@100", "NDCG@100"]
COMPARISON_CSV = "comparison_summary.csv"


def script_name() -> str:
    """Name of the running script without '.py', e.g. 'compare_exact' ('interactive' in Jupyter)."""
    path = getattr(__main__, "__file__", None)
    return os.path.splitext(os.path.basename(path))[0] if path else "interactive"


def save_result(dataset, model, method, ndcg, _map, recall, precision, results,
                seconds=None, summary_csv=COMPARISON_CSV, folder="results", keep_top=100):
    """Save one evaluated setup.

    dataset, model, method: labels, e.g. "scifact", "paecter", "rerank50"
    ndcg, _map, recall, precision: the four dicts returned by retriever.evaluate(...)
    results: the rankings returned by retriever.retrieve(...)
    seconds: run time of retriever.retrieve(...), if measured
    keep_top: documents per query kept in the run file (None keeps all)
    """
    script = script_name()

    # JSON files first, so nothing is lost if the CSV is blocked
    stem = os.path.join(folder, _safe(script), f"{_safe(dataset)}__{_safe(model)}__{_safe(method)}")
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    with open(stem + "__metrics.json", "w", encoding="utf-8") as f:
        json.dump({"ndcg": ndcg, "map": _map, "recall": recall, "precision": precision}, f, indent=2)
    with open(stem + "__run.json", "w", encoding="utf-8") as f:
        json.dump(_top(results, keep_top), f)

    all_metrics = {**ndcg, **_map, **recall, **precision}
    row = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "script": script,
        "dataset": dataset,
        "model": model,
        "method": method,
        **{metric: all_metrics.get(metric, "") for metric in SUMMARY_METRICS},
        "seconds": "" if seconds is None else round(seconds, 1),
    }
    _append_row(summary_csv, row)
    return row


def done_setups(summary_csv=COMPARISON_CSV):
    """(script, dataset, model, method) of every saved row. The compare scripts skip these."""
    if not os.path.exists(summary_csv):
        return set()
    with open(summary_csv, newline="", encoding="utf-8") as f:
        return {
            (r.get("script"), r.get("dataset"), r.get("model"), r.get("method"))
            for r in csv.DictReader(f)
        }


def _append_row(path, row, tries=10, wait_seconds=30):
    """Add a row to a CSV file. A file with other columns is renamed instead of mixed."""
    columns = list(row)
    for _ in range(tries):
        try:
            if os.path.exists(path) and os.path.getsize(path) > 0:
                with open(path, newline="", encoding="utf-8") as f:
                    header = next(csv.reader(f), None)
                if header != columns:
                    base, ext = os.path.splitext(path)
                    old = f"{base}_old_{datetime.now():%Y%m%d_%H%M%S}{ext}"
                    os.replace(path, old)
                    print(f"[result_saver] {path} had other columns; moved it to {old}")
            new_file = not os.path.exists(path) or os.path.getsize(path) == 0
            with open(path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=columns)
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
            return
        except PermissionError:
            print(f"[result_saver] Can't write {path}. Is it open in Excel? Retrying in {wait_seconds} s ...")
            time.sleep(wait_seconds)
    raise PermissionError(f"Could not write {path}; the JSON files were saved.")


def _safe(name) -> str:
    """Make a label safe to use in Windows and Linux file names."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("_")


def _top(results, keep_top):
    """Keep the keep_top best documents per query."""
    if keep_top is None:
        return results
    return {
        query_id: dict(sorted(docs.items(), key=lambda item: item[1], reverse=True)[:keep_top])
        for query_id, docs in results.items()
    }


# ---------------------------------------------------------------------------
# First version (still works; the compare scripts don't use these)
# ---------------------------------------------------------------------------

def short_name(search) -> str:
    """A readable label: the Qdrant collection name, plus '+ MaxSim rerank' for reranking."""
    if hasattr(search, "collection_name"):
        return search.collection_name
    if hasattr(search, "oversample_search"):
        return f"{search.oversample_search.collection_name} + MaxSim rerank"
    return type(search).__name__


def _ensure_folder(path: str) -> str:
    folder, filename = os.path.split(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    stem, ext = os.path.splitext(filename)
    return os.path.join(folder, _safe(stem) + ext)


def append_summary_csv(path, dataset, model_name, ndcg, _map, recall, precision, sep=","):
    """Add one row per model to a CSV table. The header is written only once."""
    all_metrics = {**ndcg, **_map, **recall, **precision}
    row = {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "dataset": dataset, "model": model_name}
    for metric in SUMMARY_METRICS:
        row[metric] = all_metrics.get(metric, "")
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row), delimiter=sep)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def save_metrics_json(path, ndcg, _map, recall, precision):
    """All metrics at every k, exactly as BEIR returned them."""
    path = _ensure_folder(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"ndcg": ndcg, "map": _map, "recall": recall, "precision": precision}, f, indent=2)
    return path


def save_run_json(path, results):
    """The rankings: for each query id, the returned document ids with their scores."""
    path = _ensure_folder(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f)
    return path
