#!/usr/bin/env python3
"""
Filter BEIR dataset to only include queries whose relevant documents
are present in the FAISS/BM25 index.

This creates new filtered versions of:
- queries.jsonl
- qrels/train.tsv
- qrels/dev.tsv (optional)

Use this when your index contains a subset of documents and you want
to avoid NDCG=0 for queries with missing relevant documents.
"""
import sys
import json
import pickle
import csv
from pathlib import Path
from typing import Set

verl_path = Path(__file__).parent.parent.parent
sys.path.insert(0, str(verl_path))

from verl.retrieval.engine.document_dataset import BeirAdapter


def load_index_doc_ids(index_type: str, index_path: str, id_mapping_path: str) -> Set[str]:
    """Load the set of document IDs present in the index."""
    print(f"\nLoading index document IDs...")
    print(f"  Index type: {index_type}")
    print(f"  ID mapping: {id_mapping_path}")

    if not Path(id_mapping_path).exists():
        raise FileNotFoundError(f"ID mapping not found: {id_mapping_path}")

    with open(id_mapping_path, 'rb') as f:
        id_mapping = pickle.load(f)

    # ID mapping is a list where index -> doc_id
    doc_ids = set(id_mapping)

    print(f"  ✓ Loaded {len(doc_ids)} document IDs from index")
    return doc_ids


def filter_dataset(
    beir_dataset_path: str,
    index_doc_ids: Set[str],
    output_suffix: str = "_filtered",
    splits: list = ["train", "dev"]
):
    """
    Filter BEIR dataset to only include queries with all relevant docs in index.

    Args:
        beir_dataset_path: Path to BEIR dataset
        index_doc_ids: Set of document IDs in the index
        output_suffix: Suffix for filtered files
        splits: Which qrels splits to filter
    """
    beir_path = Path(beir_dataset_path)

    print(f"\n{'=' * 80}")
    print(f"Filtering BEIR Dataset")
    print(f"{'=' * 80}")
    print(f"Dataset: {beir_dataset_path}")
    print(f"Index documents: {len(index_doc_ids)}")
    print(f"Output suffix: {output_suffix}")
    print(f"Splits to filter: {splits}")

    # Load original dataset
    print(f"\nLoading original dataset...")
    adapter = BeirAdapter(data_path=beir_dataset_path, split="train")
    dataset = adapter.to_unified()

    print(f"  Total queries: {len(dataset.queries)}")
    print(f"  Total documents: {len(dataset.corpus)}")
    print(f"  Total qrels: {len(dataset.qrels)}")

    # Find valid queries (all relevant docs in index)
    print(f"\nFinding valid queries...")
    valid_queries = set()
    invalid_queries = set()

    for qid, qtext in dataset.queries.items():
        if qid in dataset.qrels:
            relevant_docs = dataset.get_relevant_docs(qid)
            if all(doc_id in index_doc_ids for doc_id in relevant_docs):
                valid_queries.add(qid)
            else:
                invalid_queries.add(qid)

    print(f"  ✓ Valid queries (all relevant docs in index): {len(valid_queries)}")
    print(f"  ✗ Invalid queries (missing relevant docs): {len(invalid_queries)}")

    coverage_pct = (len(valid_queries) / len(dataset.queries) * 100) if dataset.queries else 0
    print(f"  Coverage: {coverage_pct:.1f}%")

    if len(valid_queries) == 0:
        print("\n❌ ERROR: No valid queries found! Check your index.")
        return

    # Filter queries.jsonl
    queries_file = beir_path / "queries.jsonl"
    queries_filtered = beir_path / f"queries{output_suffix}.jsonl"

    print(f"\nFiltering {queries_file.name}...")
    filtered_count = 0
    with open(queries_file, 'r', encoding='utf-8') as f_in, \
         open(queries_filtered, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            query = json.loads(line)
            qid = query['_id']
            if qid in valid_queries:
                f_out.write(line)
                filtered_count += 1

    print(f"  ✓ Wrote {filtered_count} queries to {queries_filtered.name}")

    # Filter qrels files
    for split in splits:
        qrels_file = beir_path / "qrels" / f"{split}.tsv"
        if not qrels_file.exists():
            print(f"\n⚠ Skipping {split} split (file not found)")
            continue

        qrels_filtered = beir_path / "qrels" / f"{split}{output_suffix}.tsv"

        print(f"\nFiltering qrels/{split}.tsv...")
        filtered_count = 0

        with open(qrels_file, 'r', encoding='utf-8') as f_in, \
             open(qrels_filtered, 'w', encoding='utf-8', newline='') as f_out:
            reader = csv.reader(f_in, delimiter='\t', quoting=csv.QUOTE_NONE)
            writer = csv.writer(f_out, delimiter='\t', quoting=csv.QUOTE_NONE)

            # Copy header
            header = next(reader, None)
            if header:
                writer.writerow(header)
                qid_idx = 0
                try:
                    qid_idx = header.index("query-id")
                except ValueError:
                    qid_idx = 0
            else:
                qid_idx = 0

            # Filter rows
            for row in reader:
                if len(row) < 3:
                    continue
                qid = row[qid_idx]
                if qid in valid_queries:
                    writer.writerow(row)
                    filtered_count += 1

        print(f"  ✓ Wrote {filtered_count} qrels to {qrels_filtered.name}")

    # Print summary
    print(f"\n{'=' * 80}")
    print(f"FILTERING COMPLETE")
    print(f"{'=' * 80}")
    print(f"\nFiltered files created:")
    print(f"  - {queries_filtered}")
    for split in splits:
        qrels_filtered = beir_path / "qrels" / f"{split}{output_suffix}.tsv"
        if qrels_filtered.exists():
            print(f"  - {qrels_filtered}")

    print(f"\nTo use filtered dataset in training, update your config:")
    print(f'  data.train_files="[{queries_filtered},{beir_path}/qrels/train{output_suffix}.tsv]"')

    print(f"\nStatistics:")
    print(f"  Original queries: {len(dataset.queries)}")
    print(f"  Filtered queries: {len(valid_queries)}")
    print(f"  Reduction: {len(invalid_queries)} queries ({100 - coverage_pct:.1f}%)")
    print(f"{'=' * 80}")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Filter BEIR dataset to match index documents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Filter msmarco dataset for FAISS index
  python filter_dataset_for_index.py \\
      --beir-dataset /path/to/msmarco \\
      --index-type faiss \\
      --id-mapping /path/to/msmarco/faiss/id_mapping.pkl \\
      --output-suffix _filtered

  # Filter for BM25 index
  python filter_dataset_for_index.py \\
      --beir-dataset /path/to/msmarco \\
      --index-type bm25 \\
      --id-mapping /path/to/msmarco/bm25_index/id_mapping.pkl
        """
    )

    parser.add_argument("--beir-dataset", required=True,
                       help="Path to BEIR dataset directory")
    parser.add_argument("--index-type", required=True,
                       choices=["faiss", "bm25"],
                       help="Type of index (faiss or bm25)")
    parser.add_argument("--id-mapping", required=True,
                       help="Path to ID mapping pickle file")
    parser.add_argument("--index-path",
                       help="Path to index file (optional, for verification)")
    parser.add_argument("--output-suffix", default="_filtered",
                       help="Suffix for filtered files (default: _filtered)")
    parser.add_argument("--splits", nargs="+", default=["train", "dev"],
                       help="Qrels splits to filter (default: train dev)")

    args = parser.parse_args()

    # Load index document IDs
    index_doc_ids = load_index_doc_ids(
        args.index_type,
        args.index_path or "",
        args.id_mapping
    )

    # Filter dataset
    filter_dataset(
        beir_dataset_path=args.beir_dataset,
        index_doc_ids=index_doc_ids,
        output_suffix=args.output_suffix,
        splits=args.splits
    )


if __name__ == "__main__":
    main()
