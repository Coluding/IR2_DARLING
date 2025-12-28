#!/usr/bin/env python3
"""
Simple script to test retrieval for specific query IDs.
Allows interactive testing of the retrieval system by inputting query IDs
and viewing the retrieved documents.
"""
import sys
import argparse
import csv
from pathlib import Path
from typing import List, Dict

verl_path = Path(__file__).parent.parent.parent
sys.path.insert(0, str(verl_path))

from verl.retrieval.engine.retriever import FaissRetriever
from verl.retrieval.engine.bm25_retriever import Bm25Retriever
from verl.retrieval.engine.document_dataset import BeirAdapter


def test_query_retrieval(
    beir_dataset_path: str,
    query_ids: List[str],
    retriever_type: str = "faiss",
    faiss_index_path: str = None,
    faiss_id_mapping_path: str = None,
    bm25_index_path: str = None,
    bm25_id_mapping_path: str = None,
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B",
    device: str = "cuda",
    k: int = 10,
    nprobe: int = 8,
    show_doc_text: bool = True,
    show_relevance: bool = True,
):
    """
    Test retrieval for specific query IDs.

    Args:
        beir_dataset_path: Path to BEIR dataset
        query_ids: List of query IDs to test
        retriever_type: "faiss" or "bm25"
        k: Number of documents to retrieve
        show_doc_text: Whether to show document text
        show_relevance: Whether to show relevance judgments
    """
    print("=" * 80)
    print(f"Testing {retriever_type.upper()} Retrieval System")
    print("=" * 80)
    print(f"Dataset: {beir_dataset_path}")
    print(f"Retriever: {retriever_type}")
    print(f"Top-K: {k}")
    print(f"Device: {device}")
    print("=" * 80)

    # Load dataset
    print("\nLoading dataset...")
    # Use 'train' split for msmarco and fiqa to match training pipeline
    # Training uses 'train' split (see verl/workers/reward_manager/retrieval.py:145)
    adapter = BeirAdapter(data_path=beir_dataset_path, split="train")
    doc_dataset = adapter.to_unified()

    print(f"✓ Loaded {len(doc_dataset.queries)} queries")
    print(f"✓ Loaded {len(doc_dataset.corpus)} documents")
    print(f"✓ Loaded {len(doc_dataset.qrels)} qrels")

    # Save query information to CSV files
    output_dir = Path(beir_dataset_path) / "query_info"
    output_dir.mkdir(exist_ok=True)

    # Save all query IDs
    all_queries_csv = output_dir / "all_query_ids.csv"
    print(f"\nSaving all query IDs to {all_queries_csv}...")
    with open(all_queries_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['query_id', 'query_text', 'num_relevant_docs'])
        for qid, qtext in doc_dataset.queries.items():
            num_relevant = len(doc_dataset.get_relevant_docs(qid))
            writer.writerow([qid, qtext, num_relevant])
    print(f"✓ Saved {len(doc_dataset.queries)} query IDs")

    # Check which requested query IDs are valid
    print(f"\nValidating requested query IDs...")
    valid_query_ids = []
    invalid_query_ids = []
    for qid in query_ids:
        if qid in doc_dataset.queries:
            valid_query_ids.append(qid)
        else:
            invalid_query_ids.append(qid)

    print(f"  Valid query IDs: {len(valid_query_ids)}/{len(query_ids)}")
    if invalid_query_ids:
        print(f"  ⚠ Invalid query IDs: {invalid_query_ids}")
        print(f"  Note: These IDs don't exist in the dataset")

        # Show some sample valid query IDs
        sample_ids = list(doc_dataset.queries.keys())[:20]
        print(f"\n  Sample valid query IDs (first 20):")
        for i, qid in enumerate(sample_ids, 1):
            print(f"    {i}. {qid}")

    # Save test query information
    if valid_query_ids:
        test_queries_csv = output_dir / "test_query_details.csv"
        print(f"\nSaving test query details to {test_queries_csv}...")
        with open(test_queries_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['query_id', 'query_text', 'num_relevant_docs', 'relevant_doc_ids'])
            for qid in valid_query_ids:
                qtext = doc_dataset.queries[qid]
                relevant_docs = doc_dataset.get_relevant_docs(qid)
                writer.writerow([qid, qtext, len(relevant_docs), '|'.join(relevant_docs)])
        print(f"✓ Saved details for {len(valid_query_ids)} test queries")

    # Update query_ids to only include valid ones
    if not valid_query_ids:
        print("\n❌ No valid query IDs to test!")
        return

    query_ids = valid_query_ids

    # Initialize retriever
    print(f"\nInitializing {retriever_type} retriever...")

    if retriever_type == "faiss":
        if faiss_index_path is None:
            faiss_index_path = f"{beir_dataset_path}/faiss/faiss_index.faiss"
        if faiss_id_mapping_path is None:
            faiss_id_mapping_path = f"{beir_dataset_path}/faiss/id_mapping.pkl"

        print(f"  Index: {faiss_index_path}")
        print(f"  ID Mapping: {faiss_id_mapping_path}")
        print(f"  Embedding Model: {embedding_model}")
        print(f"  nprobe: {nprobe}")

        retriever = FaissRetriever(
            faiss_index_path=faiss_index_path,
            embedding_model=embedding_model,
            id_mapping_path=faiss_id_mapping_path,
            device=device,
            max_seq_len=512,
            verbose=False,
            index_device=device,
        )
    else:
        if bm25_index_path is None:
            bm25_index_path = f"{beir_dataset_path}/bm25_index/index"
        if bm25_id_mapping_path is None:
            bm25_id_mapping_path = f"{beir_dataset_path}/bm25_index/id_mapping.pkl"

        print(f"  Index: {bm25_index_path}")
        print(f"  ID Mapping: {bm25_id_mapping_path}")

        retriever = Bm25Retriever(
            index_path=bm25_index_path,
            id_mapping_path=bm25_id_mapping_path,
            verbose=False
        )

    print("✓ Retriever initialized")

    # Process each query ID
    for i, query_id in enumerate(query_ids):
        print("\n" + "=" * 80)
        print(f"Query {i+1}/{len(query_ids)}: {query_id}")
        print("=" * 80)

        # Check if query exists
        if query_id not in doc_dataset.queries:
            print(f"❌ Query ID '{query_id}' not found in dataset!")
            print(f"Available query IDs start with: {list(doc_dataset.queries.keys())[:5]}")
            continue

        # Get query text
        query_text = doc_dataset.queries[query_id]
        print(f"\nQuery Text:")
        print(f"  {query_text}")

        # Get relevant documents (ground truth)
        relevant_docs = doc_dataset.get_relevant_docs(query_id)
        if show_relevance:
            print(f"\nRelevant Documents (Ground Truth): {len(relevant_docs)}")
            if relevant_docs:
                print(f"  {', '.join(relevant_docs[:10])}")
                if len(relevant_docs) > 10:
                    print(f"  ... and {len(relevant_docs) - 10} more")

        # Retrieve documents
        print(f"\nRetrieving top-{k} documents...")

        if retriever_type == "faiss":
            scores, indices = retriever.search([query_text], k=k, nprobe=nprobe)
            doc_ids = retriever.map_indices_to_ids(indices)[0].tolist()
            doc_scores = scores[0].tolist()
        else:
            scores, indices = retriever.search([query_text], k=k)
            if retriever.id_mapping is not None:
                doc_ids = retriever.map_indices_to_ids(indices)[0].tolist()
            else:
                doc_ids = indices[0].tolist()
            doc_scores = scores[0].tolist()

        # Display results
        print(f"\nRetrieved Documents:")
        print("-" * 80)

        hits = 0
        for rank, (doc_id, score) in enumerate(zip(doc_ids, doc_scores), 1):
            is_relevant = doc_id in relevant_docs if show_relevance else False
            if is_relevant:
                hits += 1

            relevance_marker = "✓" if is_relevant else " "

            print(f"\n{relevance_marker} Rank {rank}: {doc_id} (score: {score:.4f})")

            if show_doc_text and doc_id in doc_dataset.corpus:
                doc_text = doc_dataset.corpus[doc_id]
                # Truncate long documents
                max_len = 200
                if len(doc_text) > max_len:
                    doc_text = doc_text[:max_len] + "..."
                print(f"  Text: {doc_text}")
            elif show_doc_text:
                print(f"  Text: [Document not found in corpus]")

        # Compute metrics for this query
        if show_relevance and relevant_docs:
            print("\n" + "-" * 80)
            print("Metrics:")

            ndcg = doc_dataset.compute_ndcg_batch([query_id], [doc_ids], k=k)[0]
            recall = doc_dataset.compute_recall_batch([query_id], [doc_ids], k=k)[0]
            precision = doc_dataset.compute_precision_batch([query_id], [doc_ids], k=k)[0]
            hit = doc_dataset.compute_hit_batch([query_id], [doc_ids], k=k)[0]

            print(f"  NDCG@{k}:      {ndcg:.4f}")
            print(f"  Recall@{k}:    {recall:.4f}")
            print(f"  Precision@{k}: {precision:.4f}")
            print(f"  Hit@{k}:       {hit:.4f}")
            print(f"  Hits:          {hits}/{k}")


def main():
    parser = argparse.ArgumentParser(
        description="Test retrieval for specific query IDs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test specific query IDs with FAISS
  python test_query_retrieval.py --beir-dataset /path/to/msmarco \\
      --query-ids 1102432 1102434 1102435 --k 10

  # Test with BM25
  python test_query_retrieval.py --beir-dataset /path/to/msmarco \\
      --retriever-type bm25 --query-ids 1102432 --k 20

  # Test without showing document text
  python test_query_retrieval.py --beir-dataset /path/to/msmarco \\
      --query-ids 1102432 --no-show-doc-text
        """
    )

    # Required arguments
    parser.add_argument("--beir-dataset", required=True,
                       help="Path to BEIR dataset directory")
    parser.add_argument("--query-ids", nargs="+", required=True,
                       help="Query IDs to test (space-separated)")

    # Retriever configuration
    parser.add_argument("--retriever-type", default="faiss",
                       choices=["faiss", "bm25"],
                       help="Retriever type (default: faiss)")
    parser.add_argument("--k", type=int, default=10,
                       help="Number of documents to retrieve (default: 10)")

    # FAISS arguments
    parser.add_argument("--faiss-index", help="Path to FAISS index file")
    parser.add_argument("--faiss-id-mapping", help="Path to FAISS ID mapping file")
    parser.add_argument("--embedding-model", default="Qwen/Qwen3-Embedding-0.6B",
                       help="Embedding model for FAISS (default: Qwen/Qwen3-Embedding-0.6B)")
    parser.add_argument("--nprobe", type=int, default=8,
                       help="FAISS nprobe parameter (default: 8)")

    # BM25 arguments
    parser.add_argument("--bm25-index", help="Path to BM25 index directory")
    parser.add_argument("--bm25-id-mapping", help="Path to BM25 ID mapping file")

    # Display options
    parser.add_argument("--no-show-doc-text", action="store_true",
                       help="Don't show document text")
    parser.add_argument("--no-show-relevance", action="store_true",
                       help="Don't show relevance judgments")

    # Other arguments
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                       help="Device to use (default: cuda)")

    args = parser.parse_args()

    test_query_retrieval(
        beir_dataset_path=args.beir_dataset,
        query_ids=args.query_ids,
        retriever_type=args.retriever_type,
        faiss_index_path=args.faiss_index,
        faiss_id_mapping_path=args.faiss_id_mapping,
        bm25_index_path=args.bm25_index,
        bm25_id_mapping_path=args.bm25_id_mapping,
        embedding_model=args.embedding_model,
        device=args.device,
        k=args.k,
        nprobe=args.nprobe,
        show_doc_text=not args.no_show_doc_text,
        show_relevance=not args.no_show_relevance,
    )


if __name__ == "__main__":
    main()
