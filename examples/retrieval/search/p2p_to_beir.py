"""Turn an MPI benchmark file into a BEIR dataset, so that compare_reranking.py can run on it
like on SciFact.

Run from the repo root (where the 'datasets' folder is):
    python examples/retrieval/search/p2p_to_beir.py path/to/split_test.jsonl
    python examples/retrieval/search/p2p_to_beir.py path/to/patents_to_publications.jsonl --name patents-to-publications --papers
    python examples/retrieval/search/p2p_to_beir.py path/to/split_validation.jsonl --name paecter-validation --max-queries 5000

--name         dataset name (default patents-to-patents); the folder is datasets/<name>
--papers       the candidates are scientific papers, not patents (patents_to_publications.jsonl)
--max-queries  use only the first N query patents; the name then gets "-N", e.g. paecter-validation-5000

Both file layouts are understood:
  benchmark  one line per query patent: {"query": {...}, "pos": [5 documents], "neg": [25 documents]}
             (split_test.jsonl and patents_to_publications.jsonl have this layout)
  triplets   one line per (query patent, cited document, negative), e.g. 5 lines per query patent
A document can be a dict with an ID, title and abstract, or a plain text.

IDs: a patent gets "P" + its DOCDB family ID (or appln_id or id), a paper gets "W" + its number,
which makes it its OpenAlex ID (e.g. W1973066204). A patent and a paper never share an ID.
A document without any ID gets a fingerprint of its text ("t" + 16 hex digits).

What goes where:
  queries.jsonl    the query patents
  corpus.jsonl     every candidate (cited documents and negatives) of all queries, once each.
                   Candidates with exactly the same text are stored once, under the first ID,
                   because no search can tell them apart. Patents keep their publication number
                   as an extra field, which BEIR ignores.
  qrels/test.tsv   for each query patent, its cited documents (relevance 1)
Texts are "title [SEP] abstract", exactly as in the MPI benchmark (src/models/test_model.py).

This is a search task: every query patent searches the whole corpus, not only its own 30
candidates. The numbers are therefore not comparable with the MPI benchmark tables.

The texts come from PATSTAT (patents) and OpenAlex and Scopus (papers), which are licensed:
keep the input files and the output folders on your computer or the workstation, never on GitHub.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil

MARKER = "CREATED_BY_p2p_to_beir.txt"
QUERY_KEYS = ("query", "anchor", "q")
POSITIVE_KEYS = ("pos", "positive", "positives")
NEGATIVE_KEYS = ("neg", "negative", "negatives")
ID_KEYS = ("docdb_family_id", "appln_id", "id", "_id")


def as_document(item, prefix):
    """(id, text, extra fields, has_abstract) of one patent or paper, given as a dict or a text."""
    if isinstance(item, str):
        # No ID in the file: use a fingerprint of the text, so the same document gets the same ID
        return "t" + hashlib.sha1(item.encode("utf-8")).hexdigest()[:16], item, {}, True
    if not isinstance(item, dict):
        raise ValueError(f"A document should be a dict or a text, not {type(item).__name__}")
    abstract = (item.get("abstract") or "").strip()
    text = (item.get("title") or " ") + " [SEP] " + (item.get("abstract") or " ")
    extra = {"publication_number": item["publication_number"]} if item.get("publication_number") else {}
    for key in ID_KEYS:
        if item.get(key) is not None:
            value = str(item[key]).strip()
            # Numbers get the prefix; IDs that already start with a letter (W123, EP123A1) stay as they are
            return (value if value[:1].isalpha() else prefix + value), text, extra, bool(abstract)
    return "t" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:16], text, extra, bool(abstract)


def as_list(value):
    return value if isinstance(value, list) else [value]


def pick(record, keys, line_number):
    for key in keys:
        if key in record:
            return record[key]
    raise ValueError(f"Line {line_number}: none of {keys} found; the fields are {sorted(record)}")


class Corpus:
    """Candidates, each text once. A later candidate with the same text gets the first one's ID."""

    def __init__(self, prefix):
        self.prefix = prefix
        self.docs = {}       # ID -> {"text": ..., extra fields}
        self.by_text = {}    # text -> ID
        self.alias = {}      # ID of a merged duplicate -> ID it was merged into
        self.no_abstract = 0

    def add(self, item):
        doc_id, text, extra, has_abstract = as_document(item, self.prefix)
        if doc_id in self.alias:
            return self.alias[doc_id]
        if doc_id in self.docs:
            return doc_id
        first = self.by_text.get(text)
        if first is not None:  # same text as an earlier candidate with another ID
            self.alias[doc_id] = first
            return first
        self.by_text[text] = doc_id
        self.docs[doc_id] = {"text": text, **extra}
        self.no_abstract += not has_abstract
        return doc_id


def read_benchmark_file(path, max_queries=None, papers=False):
    queries, positives = {}, {}
    corpus = Corpus("W" if papers else "P")
    lines = 0
    with open(path, encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if isinstance(record, list) and len(record) == 3:  # [query, positive, negative]
                record = {"query": record[0], "pos": record[1], "neg": record[2]}
            query_id, query_text, query_extra, _ = as_document(pick(record, QUERY_KEYS, line_number), "P")
            if query_id not in queries:
                if max_queries and len(queries) == max_queries:
                    continue  # keep reading: later lines may belong to queries we already have
                queries[query_id] = {"text": query_text, **query_extra}
                positives[query_id] = []
            lines += 1
            for item in as_list(pick(record, POSITIVE_KEYS, line_number)):
                doc_id = corpus.add(item)
                if doc_id not in positives[query_id]:
                    positives[query_id].append(doc_id)
            for item in as_list(pick(record, NEGATIVE_KEYS, line_number)):
                corpus.add(item)
    qrels = [(q, d, 1) for q, docs in positives.items() for d in docs]
    return queries, corpus, qrels, lines


def write_beir(queries, corpus, qrels, out_dir, source):
    if os.path.exists(out_dir) and not os.path.exists(os.path.join(out_dir, MARKER)):
        raise SystemExit(f"{out_dir} exists but was not made by this script; move it away first.")
    tmp = out_dir + ".writing"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "qrels"))
    try:
        with open(os.path.join(tmp, "corpus.jsonl"), "w", encoding="utf-8") as f:
            for doc_id, doc in corpus.docs.items():
                # Empty title: BEIR then encodes exactly "title [SEP] abstract"
                line = {"_id": doc_id, "title": "", **doc}
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
        with open(os.path.join(tmp, "queries.jsonl"), "w", encoding="utf-8") as f:
            for query_id, query in queries.items():
                f.write(json.dumps({"_id": query_id, **query}, ensure_ascii=False) + "\n")
        with open(os.path.join(tmp, "qrels", "test.tsv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["query-id", "corpus-id", "score"])
            writer.writerows(qrels)
        with open(os.path.join(tmp, MARKER), "w", encoding="utf-8") as f:
            f.write(f"Made from {os.path.abspath(source)}\n")
        shutil.rmtree(out_dir, ignore_errors=True)  # an older version made by this script
        os.replace(tmp, out_dir)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmark_file", help="path to split_test.jsonl, patents_to_publications.jsonl or split_validation.jsonl")
    parser.add_argument("--name", default="patents-to-patents", help="dataset name (folder in datasets/)")
    parser.add_argument("--papers", action="store_true", help="the candidates are papers (patents_to_publications.jsonl)")
    parser.add_argument("--max-queries", type=int, default=None, help="use only the first N query patents")
    args = parser.parse_args()

    queries, corpus, qrels, lines = read_benchmark_file(args.benchmark_file, args.max_queries, args.papers)
    name = args.name + (f"-{args.max_queries}" if args.max_queries else "")
    out_dir = os.path.join("datasets", name)
    write_beir(queries, corpus, qrels, out_dir, args.benchmark_file)

    kind = "papers" if args.papers else "patents"
    n = max(len(queries), 1)
    print(f"Saved {out_dir}")
    print(f"  lines used:          {lines:,}  ({lines / n:.1f} per query patent)")
    print(f"  query patents:       {len(queries):,}")
    print(f"  corpus documents:    {len(corpus.docs):,} {kind}, each text once"
          f" ({len(corpus.alias):,} candidates with the same text as another were merged)")
    print(f"  relevant pairs:      {len(qrels):,}  ({len(qrels) / n:.1f} per query patent)")
    print(f"  query patents that are also in the corpus: {sum(q in corpus.docs for q in queries):,}")
    print(f"  corpus documents without an abstract (title only): {corpus.no_abstract:,}")
    if queries and corpus.docs:
        print(f"  ID examples:         query {next(iter(queries))}, document {next(iter(corpus.docs))}")
    print(f'Next: make sure "{name}" is in DATASETS in compare_reranking.py, then run it.')


if __name__ == "__main__":
    main()
