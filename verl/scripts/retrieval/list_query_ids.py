#!/usr/bin/env python3
"""
Quick script to list available query IDs from the BEIR dataset.
Helps you find valid query IDs for testing retrieval.
"""
import sys
import argparse
from pathlib import Path

verl_path = Path(__file__).parent.parent.parent
sys.path.insert(0, str(verl_path))

from verl.retrieval.engine.document_dataset import BeirAdapter


def list_query_ids(beir_dataset_path: str, split: str = None, limit: int = 20):
    """List available query IDs from the dataset."""
    # Auto-detect split based on dataset if not specified
    if split is None:
        if 'fiqa' in beir_dataset_path or 'msmarco' in beir_dataset_path:
            split = "train"
        else:
            split = "dev"

    print(f"Loading {split} split from {beir_dataset_path}...")

    adapter = BeirAdapter(data_path=beir_dataset_path, split=split)
    doc_dataset = adapter.to_unified()

    query_ids = list(doc_dataset.queries.keys())

    print(f"\nTotal queries in {split} split: {len(query_ids)}")
    print(f"\nFirst {limit} query IDs with text:\n")
    print("=" * 100)

    for i, qid in enumerate(query_ids[:limit]):
        query_text = doc_dataset.queries[qid]
        # Truncate long queries
        if len(query_text) > 80:
            query_text = query_text[:77] + "..."
        print(f"{qid:15s} | {query_text}")

    print("=" * 100)
    print(f"\nTo test these queries, use:")
    print(f"  --query-ids {' '.join(query_ids[:3])}")


def main():
    parser = argparse.ArgumentParser(description="List available query IDs from BEIR dataset")
    parser.add_argument("--beir-dataset", required=True, help="Path to BEIR dataset")
    parser.add_argument("--split", default=None, choices=["train", "dev", "test"],
                       help="Dataset split (default: auto-detect based on dataset - 'train' for msmarco/fiqa, 'dev' for others)")
    parser.add_argument("--limit", type=int, default=20,
                       help="Number of queries to display (default: 20)")

    args = parser.parse_args()

    list_query_ids(args.beir_dataset, args.split, args.limit)


if __name__ == "__main__":
    main()
