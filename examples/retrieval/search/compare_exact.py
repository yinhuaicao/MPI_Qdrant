"""Experiment 1 of the Qdrant late-interaction article, extended to PaECTER and Pat-SPECTER.

Every model runs two setups on every dataset, both with exact search (no HNSW index):
  dense       one pooled vector per text (mean pooling or [CLS], whatever the model uses)
  maxsim_all  the token vectors of every document are stored in Qdrant, and MaxSim is
              computed against ALL documents
BM25, SPLADE and ColBERT run as reference setups.

Results go to comparison_summary.csv and results/compare_exact/ (see result_saver.py).
Setups already saved are skipped, so after a crash or Ctrl+C just start the script again.

Start Qdrant, then run from the repo root (where the 'datasets' folder is):
    python examples/retrieval/search/compare_exact.py
"""
import gc
import logging
import os
import time
import traceback
from functools import partial

from beir.retrieval.evaluation import EvaluateRetrieval
from qdrant_client import QdrantClient, models
from tqdm import tqdm

from beir_qdrant.retrieval.models.fastembed import SparseFastEmbedModelAdapter
from beir_qdrant.retrieval.models.sentence_transformers import (
    SentenceTransformerModelAdapter,
    TokenEmbeddingsSentenceTransformerModelAdapter,
)
from beir_qdrant.retrieval.search.dense import DenseQdrantSearch
from beir_qdrant.retrieval.search.multi_vector import MultiVectorQdrantSearch
from beir_qdrant.retrieval.search.sparse import SparseQdrantSearch

from beir_data import load_dataset
from result_saver import done_setups, save_result, script_name

# ------------------------------- settings -------------------------------

# The article's datasets for this experiment. ArguAna comes last: its queries are
# whole arguments, so MaxSim over all documents takes hours there.
DATASETS = ["scifact", "nfcorpus", "arguana"]

# label: (Hugging Face model, GPU batch size). Lower the batch size if you see "CUDA out of memory".
MODELS = {
    "all-MiniLM-L6-v2": ("sentence-transformers/all-MiniLM-L6-v2", 128),
    "bge-small-en": ("BAAI/bge-small-en", 128),
    "paecter": ("mpi-inno-comp/paecter", 32),
    "pat_specter": ("mpi-inno-comp/pat_specter", 32),
}

# Reference setups; delete any you don't want.
REFERENCES = ["bm25", "splade", "colbert"]

# ------------------------------------------------------------------------

logging.basicConfig(level=logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

client = QdrantClient("http://localhost:6333", timeout=300)


def exact_search():
    """As in the article's script: exact search, never build HNSW, delete the collection afterwards."""
    return dict(
        initialize=True,
        clean_up=True,
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1_000_000_000),
        search_params=models.SearchParams(exact=True),
    )


class LeanMultiVectorQdrantSearch(MultiVectorQdrantSearch):
    """MultiVectorQdrantSearch with lighter query handling. The results are the same.

    The original turns the token vectors of ALL queries into Python lists before searching,
    which needs more than 10 GB of RAM for ArguAna with PaECTER. Here each query is converted
    just before it is sent, and only doc_id is fetched instead of the whole document.
    """

    def handle_queries(self, queries, limit):
        query_ids, query_texts = zip(*queries.items())
        embeddings = self.model.encode_queries(query_texts, batch_size=self.model_batch_size)
        results = {}
        for query_id, embedding in tqdm(
            zip(query_ids, embeddings), total=len(query_ids), desc="Queries"
        ):
            response = self.qdrant_client.query_points(
                collection_name=self.collection_name,
                query=self.convert_embeddings_to_qdrant_format([embedding])[0],
                using=self.vector_name,
                limit=limit,
                with_payload=["doc_id"],
                with_vectors=False,
                search_params=self.search_params,
            )
            results[query_id] = {point.payload["doc_id"]: point.score for point in response.points}
        return results


def dense(dataset, label, hf_id, gpu_batch):
    return DenseQdrantSearch(
        client,
        model=SentenceTransformerModelAdapter(model_path=hf_id),
        collection_name=f"{dataset}-{label}",
        vector_name=label,
        batch_size=128,
        model_batch_size=gpu_batch,
        **exact_search(),
    )


def maxsim_all(dataset, label, hf_id, gpu_batch):
    return LeanMultiVectorQdrantSearch(
        client,
        model=TokenEmbeddingsSentenceTransformerModelAdapter(model_path=hf_id),
        collection_name=f"{dataset}-{label}-token-embeddings",
        vector_name=f"{label}-token-embeddings",
        # Documents per upload request. Qdrant refuses requests over 32 MB; one PaECTER document
        # with 512 token vectors is about 11 MB as JSON, so 8 (the article's value) would fail.
        batch_size=2,
        model_batch_size=gpu_batch,
        **exact_search(),
    )


def bm25(dataset):
    # Qdrant's BM25: FastEmbed gives the term-frequency part, Qdrant adds IDF.
    return SparseQdrantSearch(
        client,
        model=SparseFastEmbedModelAdapter(model_name="Qdrant/bm25"),
        collection_name=f"{dataset}-bm25",
        vector_name="bm25",
        modifier=models.Modifier.IDF,
        batch_size=128,
        model_batch_size=128,
        **exact_search(),
    )


def splade(dataset):  # as in evaluate_all_exact.py
    return SparseQdrantSearch(
        client,
        model=SparseFastEmbedModelAdapter(model_name="prithvida/Splade_PP_en_v1"),
        collection_name=f"{dataset}-splade",
        vector_name="splade",
        batch_size=128,
        model_batch_size=128,
        **exact_search(),
    )


def colbert(dataset):  # as in evaluate_all_exact.py
    os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")  # colbert-ai imports GitPython; git isn't needed
    from beir_qdrant.retrieval.models.colbert import ColbertModelAdapter

    return MultiVectorQdrantSearch(
        client,
        model=ColbertModelAdapter(
            model_name="colbert-ir/colbertv2.0", query_maxlen=32, doc_maxlen=512
        ),
        collection_name=f"{dataset}-colbert",
        vector_name="colbert",
        batch_size=8,
        model_batch_size=128,
        **exact_search(),
    )


def plan(dataset):
    """All setups for one dataset: (model label, method, function that creates the search)."""
    steps = []
    if "bm25" in REFERENCES:
        steps.append(("bm25", "sparse", partial(bm25, dataset)))
    if "splade" in REFERENCES:
        steps.append(("splade-pp-en-v1", "sparse", partial(splade, dataset)))
    if "colbert" in REFERENCES:
        steps.append(("colbertv2.0", "maxsim_all", partial(colbert, dataset)))
    for label, (hf_id, gpu_batch) in MODELS.items():
        steps.append((label, "dense", partial(dense, dataset, label, hf_id, gpu_batch)))
        steps.append((label, "maxsim_all", partial(maxsim_all, dataset, label, hf_id, gpu_batch)))
    return steps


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


def main():
    script = script_name()
    done = done_setups()
    failed = []
    for dataset in DATASETS:
        todo = [step for step in plan(dataset) if (script, dataset, step[0], step[1]) not in done]
        if not todo:
            print(f"{dataset}: all setups already saved")
            continue
        try:
            corpus, queries, qrels = load_dataset(dataset)
        except Exception:
            traceback.print_exc()
            failed.append(f"{dataset}: could not load the dataset")
            continue
        for label, method, make_search in todo:
            print(f"\n=== {dataset} | {label} | {method}")
            search = retriever = results = None
            try:
                search = make_search()  # the model is loaded here
                retriever = EvaluateRetrieval(search)  # k = 1, 3, 5, 10, 100, 1000, as in the article
                start = time.perf_counter()
                results = retriever.retrieve(corpus, queries)
                seconds = time.perf_counter() - start
                ndcg, _map, recall, precision = retriever.evaluate(qrels, results, retriever.k_values)
                save_result(dataset, label, method, ndcg, _map, recall, precision, results, seconds=seconds)
                print(f"NDCG@10 = {ndcg['NDCG@10']:.4f}   ({seconds / 60:.1f} min)")
            except Exception:
                traceback.print_exc()
                failed.append(f"{dataset} | {label} | {method}")
                if search is not None:
                    drop_collection(search.collection_name)
            finally:
                search = retriever = results = None
                free_gpu_memory()

    if failed:
        print("\nFailed setups (start the script again to retry only these):")
        for item in failed:
            print("  " + item)
    table_script = os.path.join(os.path.dirname(__file__), "make_comparison_table.py")
    print(f"\nFinished. To see the table: python {table_script}")


if __name__ == "__main__":
    main()
