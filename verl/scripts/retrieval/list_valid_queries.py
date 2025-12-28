#!/usr/bin/env python3
"""
Quick script to list valid query IDs from a BEIR dataset.
Useful for finding query IDs to use in tests.
"""
import sys
import argparse
import csv
from pathlib import Path

verl_path = Path(__file__).parent.parent.parent
sys.path.insert(0, str(verl_path))

from verl.retrieval.engine.document_dataset import BeirAdapter


def list_query_ids(
    beir_dataset_path: str,
    split: str = None,
    num_samples: int = 50,
    save_csv: bool = True,
    show_details: bool = False,
):
    """List query IDs from a BEIR dataset."""
    print(f"Loading BEIR dataset from: {beir_dataset_path}")

    # Auto-detect split if not specified (match training pipeline behavior)
    if split is None:
        dataset_name = Path(beir_dataset_path).name.lower()
        if 'fiqa' in dataset_name or 'msmarco' in dataset_name:
            split = "train"
        else:
            split = "dev"
        print(f"Auto-detected split: {split}")
    else:
        print(f"Split: {split}")

    print("=" * 80)

    try:
        adapter = BeirAdapter(data_path=beir_dataset_path, split=split)
        doc_dataset = adapter.to_unified()
    except Exception as e:
        print(f"\n❌ Error loading dataset: {e}")
        print(f"\nTroubleshooting:")
        print(f"  1. Check that the dataset path exists: {beir_dataset_path}")
        print(f"  2. Verify the split '{split}' is available for this dataset")
        print(f"  3. Try specifying a different split with --split")
        return

    print(f"\n✓ Loaded {len(doc_dataset.queries)} queries")
    print(f"✓ Loaded {len(doc_dataset.corpus)} documents")
    print(f"✓ Loaded {len(doc_dataset.qrels)} qrels")

    # Get query IDs
    all_query_ids = list(doc_dataset.queries.keys())

    # Show samples
    print(f"\n{'=' * 80}")
    print(f"Sample Query IDs (first {min(num_samples, len(all_query_ids))}):")
    print(f"{'=' * 80}")

    for i, qid in enumerate(all_query_ids[:num_samples], 1):
        if show_details:
            query_text = doc_dataset.queries[qid]
            relevant_docs = doc_dataset.get_relevant_docs(qid)
            # Truncate long queries
            if len(query_text) > 80:
                query_text = query_text[:77] + "..."
            print(f"{i:3d}. {qid:10s} | {len(relevant_docs):3d} relevant docs | {query_text}")
        else:
            print(f"{i:3d}. {qid}")

    # Save to CSV if requested
    if save_csv:
        output_dir = Path(beir_dataset_path) / "query_info"
        output_dir.mkdir(exist_ok=True)
        csv_path = output_dir / f"all_query_ids_{split}.csv"

        print(f"\n{'=' * 80}")
        print(f"Saving all query IDs to: {csv_path}")
        print(f"{'=' * 80}")

        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['query_id', 'query_text', 'num_relevant_docs', 'relevant_doc_ids'])
            for qid in all_query_ids:
                query_text = doc_dataset.queries[qid]
                relevant_docs = doc_dataset.get_relevant_docs(qid)
                writer.writerow([qid, query_text, len(relevant_docs), '|'.join(relevant_docs)])

        print(f"✓ Saved {len(all_query_ids)} query IDs to CSV")
        print(f"\nYou can now use these query IDs for testing:")
        print(f"  python test_query_retrieval.py --beir-dataset {beir_dataset_path} \\")
        print(f"    --query-ids {' '.join(all_query_ids[:5])}")


def main():
    parser = argparse.ArgumentParser(
        description="List valid query IDs from a BEIR dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # List first 50 query IDs from msmarco (train split)
  python list_valid_queries.py --beir-dataset /path/to/msmarco

  # List 100 query IDs with details
  python list_valid_queries.py --beir-dataset /path/to/msmarco \\
      --num-samples 100 --show-details

  # List query IDs from dev split
  python list_valid_queries.py --beir-dataset /path/to/fiqa \\
      --split dev
        """
    )

    parser.add_argument("--beir-dataset", required=True,
                       help="Path to BEIR dataset directory")
    parser.add_argument("--split", default=None,
                       choices=["train", "dev", "test"],
                       help="Dataset split (default: auto-detect based on dataset name)")
    parser.add_argument("--num-samples", type=int, default=50,
                       help="Number of sample query IDs to display (default: 50)")
    parser.add_argument("--show-details", action="store_true",
                       help="Show query text and number of relevant docs")
    parser.add_argument("--no-csv", action="store_true",
                       help="Don't save to CSV file")

    args = parser.parse_args()

    list_query_ids(
        beir_dataset_path=args.beir_dataset,
        split=args.split,
        num_samples=args.num_samples,
        save_csv=not args.no_csv,
        show_details=args.show_details,
    )


if __name__ == "__main__":
    main()
