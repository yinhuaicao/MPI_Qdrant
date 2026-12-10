"""Load BEIR datasets for the compare scripts, with a fallback when the BEIR server is down.

load_dataset("nfcorpus") returns (corpus, queries, qrels) of the test split:
  1. If datasets/nfcorpus already exists, it is used as it is (no internet needed).
  2. Otherwise nfcorpus.zip is downloaded from the BEIR server (TU Darmstadt), with time
     limits and one retry.
  3. If that server can't be reached, the same data is copied from the BEIR team's
     Hugging Face pages (BeIR/nfcorpus and BeIR/nfcorpus-qrels).
With TRY_BEIR_SERVER = False (below), step 2 is skipped and Hugging Face is used directly.

To download datasets ahead of a long run (from the folder where you run the scripts):
    python examples/retrieval/search/beir_data.py nfcorpus arguana scidocs fiqa trec-covid webis-touche2020
"""
import gzip
import json
import math
import os
import shutil
import sys
import time
import zipfile

import requests
from beir.datasets.data_loader import GenericDataLoader
from tqdm import tqdm

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"
FOLDER = "datasets"

# The BEIR server (TU Darmstadt) is unreachable at the moment, so datasets come straight
# from Hugging Face. Set this to True to try the BEIR server first again.
TRY_BEIR_SERVER = False


def load_dataset(name, split="test"):
    """(corpus, queries, qrels) of one BEIR dataset."""
    return GenericDataLoader(data_folder=ensure_dataset(name)).load(split=split)


def ensure_dataset(name):
    """Make sure datasets/<name> exists and return its path."""
    path = os.path.join(FOLDER, name)
    if os.path.isdir(path):
        return path
    if name.startswith(("patents-to-patents", "patents-to-publications", "paecter-validation")):
        raise FileNotFoundError(
            f"{path} does not exist. Make it from the MPI patent file first with "
            "examples/retrieval/search/p2p_to_beir.py (see the commands at the top of that script)."
        )
    os.makedirs(FOLDER, exist_ok=True)
    if not TRY_BEIR_SERVER:
        print(f"[beir_data] {name}: copying it from Hugging Face ...")
        _from_hugging_face(name)
        print(f"[beir_data] {name}: ready in {path}")
        return path
    try:
        _from_beir_server(name)
    except Exception as server_error:
        print(f"[beir_data] {name}: BEIR server failed ({server_error}).")
        print(f"[beir_data] {name}: copying it from Hugging Face instead ...")
        try:
            _from_hugging_face(name)
        except Exception as hf_error:
            raise RuntimeError(
                f"Could not get {name} from the BEIR server or from Hugging Face. "
                f"Hugging Face said: {hf_error}"
            ) from server_error
    print(f"[beir_data] {name}: ready in {path}")
    return path


def _from_beir_server(name, tries=2):
    zip_path = os.path.join(FOLDER, f"{name}.zip")
    for attempt in range(1, tries + 1):
        try:
            if not os.path.isfile(zip_path):
                _download(BEIR_URL.format(name), zip_path)
            _unzip(zip_path, name)
            return
        except (requests.RequestException, zipfile.BadZipFile) as error:
            if isinstance(error, zipfile.BadZipFile):
                os.remove(zip_path)  # a broken, half-finished download
            if attempt == tries:
                raise
            print(f"[beir_data] {name}: {error}. Trying again in 30 s ...")
            time.sleep(30)


def _download(url, zip_path):
    """Download with time limits: 30 s to connect, 120 s without any data."""
    part = zip_path + ".part"
    try:
        with requests.get(url, stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            total = int(response.headers.get("Content-Length", 0))
            with open(part, "wb") as f, tqdm(
                total=total, unit="B", unit_scale=True, desc=os.path.basename(zip_path)
            ) as bar:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    bar.update(len(chunk))
        os.replace(part, zip_path)
    finally:
        if os.path.exists(part):  # only left over if the download failed
            os.remove(part)


def _unzip(zip_path, name):
    """Unzip into a temporary folder first, so an interrupted unzip leaves no half dataset."""
    tmp = os.path.join(FOLDER, f"{name}.unzipping")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(tmp)
    root = next(
        (folder for folder, _, files in os.walk(tmp) if "corpus.jsonl" in files), None
    )
    if root is None:
        raise zipfile.BadZipFile(f"{zip_path} contains no corpus.jsonl")
    os.replace(root, os.path.join(FOLDER, name))
    shutil.rmtree(tmp, ignore_errors=True)


def _from_hugging_face(name):
    from huggingface_hub import hf_hub_download, list_repo_files

    repo = f"BeIR/{name}"
    files = list_repo_files(repo, repo_type="dataset")
    tmp = os.path.join(FOLDER, f"{name}.downloading")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "qrels"))
    try:
        for part in ("corpus", "queries"):
            _hf_part_to_jsonl(repo, files, part, os.path.join(tmp, f"{part}.jsonl"))
        qrels = hf_hub_download(f"{repo}-qrels", "test.tsv", repo_type="dataset")
        shutil.copyfile(qrels, os.path.join(tmp, "qrels", "test.tsv"))
        os.replace(tmp, os.path.join(FOLDER, name))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # only left over if something failed


def _hf_part_to_jsonl(repo, files, part, out_path):
    """Write corpus.jsonl or queries.jsonl from the Hugging Face copy.

    The BeIR pages now store parquet files (corpus/corpus-00000-of-0000N.parquet);
    older versions had corpus.jsonl.gz. Both are handled.
    """
    from huggingface_hub import hf_hub_download

    shards = sorted(f for f in files if f.startswith(f"{part}/") and f.endswith(".parquet"))
    if shards:
        import pandas as pd

        with open(out_path, "w", encoding="utf-8") as out:
            for shard in shards:
                table = pd.read_parquet(hf_hub_download(repo, shard, repo_type="dataset"))
                titles = table["title"] if "title" in table.columns else [""] * len(table)
                for doc_id, title, text in zip(table["_id"], titles, table["text"]):
                    record = {"_id": str(doc_id), "title": _as_text(title), "text": _as_text(text)}
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
        return
    if f"{part}.jsonl.gz" in files:
        source = hf_hub_download(repo, f"{part}.jsonl.gz", repo_type="dataset")
        with gzip.open(source, "rb") as fin, open(out_path, "wb") as fout:
            shutil.copyfileobj(fin, fout)
        return
    raise FileNotFoundError(f"No {part} files in {repo}. Files there: {files[:20]}")


def _as_text(value):
    """Empty string for missing values (None or NaN), otherwise the value as text."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


if __name__ == "__main__":
    problems = []
    for dataset_name in sys.argv[1:] or ["scifact"]:
        try:
            ensure_dataset(dataset_name)
        except Exception as error:
            print(f"[beir_data] {dataset_name}: FAILED: {error}")
            problems.append(dataset_name)
    print("All datasets ready." if not problems else f"Failed: {', '.join(problems)}")
