"""Experiment 2 of the Qdrant late-interaction article, extended to PaECTER and Pat-SPECTER.

For every model on every dataset:
  dense     the pooled vector finds the top 10 (exact search)
  rerank50  the pooled vector finds the top 50, the same model's token vectors rerank
            them with MaxSim, and the best 10 are kept. Token vectors are computed on
            the fly for the 50 candidates and never stored.
Only k = 10 is evaluated, as in the article: with a larger k the reranker would take k x 5 candidates.

Results go to comparison_summary.csv and results/compare_reranking/ (see result_saver.py).
Setups already saved are skipped, so after a crash or Ctrl+C just start the script again.

Start Qdrant (ports 6333 and 6334), then run from the repo root (where the 'datasets' folder is):
    python examples/retrieval/search/compare_reranking.py
"""
import gc
import logging
import os
import time
import traceback

from beir.retrieval.evaluation import EvaluateRetrieval
from qdrant_client import QdrantClient, models

from beir_qdrant.retrieval.models.sentence_transformers import (
    TokenEmbeddingsSentenceTransformerModelAdapter,
)
from beir_qdrant.retrieval.search.dense import DenseQdrantSearch
from beir_qdrant.retrieval.search.multi_vector.multi_vector_reranking import (
    MultiVectorReranking,
)

from beir_data import load_dataset
from result_saver import done_setups, save_result, script_name

# ------------------------------- settings -------------------------------

# Small datasets first. The last three are the article's large ones (57K, 171K and
# 382K documents): encoding them with PaECTER takes about an hour or more each.
DATASETS = [
    # Setups that are already saved are skipped (no loading, no encoding), so after adding a
    # model only that model runs. Put "#" before a dataset to leave it out of this run.
    "patents-to-patents",  # MPI test file, made with p2p_to_beir.py <path>/split_test.jsonl
    # MPI patent-to-paper test (Pat-SPECTER paper): 1,000 patents, each with 5 cited and 25 other papers.
    # Made with: p2p_to_beir.py <path>/patents_to_publications.jsonl --name patents-to-publications --papers
    "patents-to-publications",
    # MPI validation file, first 5,000 focal patents. Made with:
    #   python examples/retrieval/search/p2p_to_beir.py <path>/split_validation.jsonl --name paecter-validation --max-queries 5000
    "paecter-validation-5000",
    "scifact",
    "nfcorpus",
    "arguana",
    "scidocs",  # citation-based like PaECTER's and Pat-SPECTER's training (meeting plan, step 2)
    "fiqa",  # the last three are large: 57K, 171K and 382K documents
    "trec-covid",
    "webis-touche2020",
]

# label: (Hugging Face model, GPU batch size). Lower the batch size if you see "CUDA out of memory".
MODELS = {
    "all-MiniLM-L6-v2": ("sentence-transformers/all-MiniLM-L6-v2", 128),
    "bge-small-en": ("BAAI/bge-small-en", 128),
    "paecter": ("mpi-inno-comp/paecter", 32),
    "pat_specter": ("mpi-inno-comp/pat_specter", 32),
    # 568M parameters, multilingual. Dense vector: [CLS]. Like for the others, MaxSim uses its plain
    # output token vectors, not its own trained multi-vector layer.
    "bge-m3": ("BAAI/bge-m3", 32),
}

# Most tokens read per text. BGE-M3 accepts 8,192; the other models stop at 512 (MiniLM at 256),
# so BGE-M3 is capped too: a fair comparison, and long documents don't fill the GPU.
MAX_TOKENS = {"bge-m3": 512}

OVERSAMPLE_FACTOR = 5  # 10 x 5 = 50 candidates, as in the article

# ------------------------------------------------------------------------

logging.basicConfig(level=logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

# gRPC (port 6334) uploads faster. Delete prefer_grpc=True if only port 6333 is open.
client = QdrantClient("http://localhost:6333", prefer_grpc=True, timeout=300)


def drop_collection(name):
    try:
        if client.collection_exists(name):
            client.delete_collection(name)
    except Exception:
        pass


def free_gpu_memory():
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def evaluate_and_save(dataset, label, method, search, corpus, queries, qrels):
    retriever = EvaluateRetrieval(search, k_values=[10])
    start = time.perf_counter()
    results = retriever.retrieve(corpus, queries)
    seconds = time.perf_counter() - start
    ndcg, _map, recall, precision = retriever.evaluate(qrels, results, retriever.k_values)
    save_result(dataset, label, method, ndcg, _map, recall, precision, results, seconds=seconds)
    print(f"NDCG@10 = {ndcg['NDCG@10']:.4f}   ({seconds / 60:.1f} min)")


def main():
    script = script_name()
    done = done_setups()
    failed = []
    for dataset in DATASETS:
        todo = {
            label: [m for m in ("dense", "rerank50") if (script, dataset, label, m) not in done]
            for label in MODELS
        }
        if not any(todo.values()):
            print(f"{dataset}: all setups already saved")
            continue
        try:
            corpus, queries, qrels = load_dataset(dataset)
        except Exception:
            traceback.print_exc()
            failed.append(f"{dataset}: could not load the dataset")
            continue

        for label, (hf_id, gpu_batch) in MODELS.items():
            if not todo[label]:
                continue
            token_model = dense = rerank = None
            try:
                # Load the model once. The token adapter contains the normal adapter,
                # which gives the pooled vector for the first stage.
                token_model = TokenEmbeddingsSentenceTransformerModelAdapter(model_path=hf_id)
                if label in MAX_TOKENS:  # one model encodes both queries and documents
                    token_model._model.q_model.max_seq_length = MAX_TOKENS[label]
                dense = DenseQdrantSearch(
                    client,
                    model=token_model._model,
                    collection_name=f"{dataset}-{label}",
                    vector_name=label,
                    initialize=True,
                    clean_up=False,  # deleted below, after both setups
                    optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1_000_000_000),
                    search_params=models.SearchParams(exact=True),
                    batch_size=128,
                    model_batch_size=gpu_batch,
                )
                rerank = MultiVectorReranking(
                    oversample_search=dense,
                    rerank_model=token_model,
                    oversample_factor=OVERSAMPLE_FACTOR,
                )
                for method, search in (("dense", dense), ("rerank50", rerank)):
                    if method in todo[label]:
                        print(f"\n=== {dataset} | {label} | {method}")
                        evaluate_and_save(dataset, label, method, search, corpus, queries, qrels)
            except Exception:
                traceback.print_exc()
                failed.append(f"{dataset} | {label}")
            finally:
                if dense is not None:
                    drop_collection(dense.collection_name)
                token_model = dense = rerank = None
                free_gpu_memory()

    if failed:
        print("\nFailed (start the script again to retry only these):")
        for item in failed:
            print("  " + item)
    table_script = os.path.join(os.path.dirname(__file__), "make_comparison_table.py")
    print(f"\nFinished. To see the table: python {table_script}")


if __name__ == "__main__":
    main()
