#!/usr/bin/env python3
"""
Debug script to test what's happening during training retrieval.
This mimics the exact flow of the RetrievalRewardManager to identify
why documents show as "N/A" during training.
"""
import sys
import argparse
import csv
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict

verl_path = Path(__file__).parent.parent.parent
sys.path.insert(0, str(verl_path))

from verl.retrieval.engine.retriever import FaissRetriever
from verl.retrieval.engine.bm25_retriever import Bm25Retriever
from verl.retrieval.engine.document_dataset import BeirAdapter


def debug_retrieval_pipeline(
    beir_dataset_path: str,
    retriever_type: str = "faiss",
    faiss_index_path: str = None,
    faiss_id_mapping_path: str = None,
    bm25_index_path: str = None,
    bm25_id_mapping_path: str = None,
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B",
    device: str = "cuda",
    k: int = 20,
    nprobe: int = 16,
    test_query_ids: List[str] = None,
):
    """
    Debug the retrieval pipeline by testing each step.
    """
    print("=" * 100)
    print("RETRIEVAL PIPELINE DEBUG")
    print("=" * 100)

    # Step 1: Load BEIR dataset (same as training)
    print("\n[STEP 1] Loading BEIR dataset...")
    adapter = BeirAdapter(data_path=beir_dataset_path, split="train")
    doc_dataset = adapter.to_unified()

    print(f"  ✓ Loaded {len(doc_dataset.queries)} queries")
    print(f"  ✓ Loaded {len(doc_dataset.corpus)} documents in corpus")
    print(f"  ✓ Loaded {len(doc_dataset.qrels)} qrels")

    # Save query information
    output_dir = Path(beir_dataset_path) / "query_info"
    output_dir.mkdir(exist_ok=True)

    # Save all query IDs to CSV (only first time or when requested)
    all_queries_csv = output_dir / "all_query_ids.csv"
    if not all_queries_csv.exists():
        print(f"\n  Saving all query IDs to {all_queries_csv}...")
        with open(all_queries_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['query_id', 'query_text', 'num_relevant_docs'])
            for qid, qtext in doc_dataset.queries.items():
                num_relevant = len(doc_dataset.get_relevant_docs(qid))
                writer.writerow([qid, qtext, num_relevant])
        print(f"  ✓ Saved {len(doc_dataset.queries)} query IDs")
    else:
        print(f"\n  All query IDs already saved to {all_queries_csv}")

    # Validate test query IDs
    if test_query_ids:
        print(f"\n  Validating {len(test_query_ids)} test query IDs...")
        valid_query_ids = []
        invalid_query_ids = []
        for qid in test_query_ids:
            if qid in doc_dataset.queries:
                valid_query_ids.append(qid)
            else:
                invalid_query_ids.append(qid)

        print(f"  ✓ Valid query IDs: {len(valid_query_ids)}/{len(test_query_ids)}")
        if invalid_query_ids:
            print(f"  ✗ Invalid query IDs: {invalid_query_ids}")
            print(f"    These query IDs don't exist in the dataset!")

            # Show some sample valid IDs
            sample_ids = list(doc_dataset.queries.keys())[:20]
            print(f"\n  Sample valid query IDs from dataset (first 20):")
            for i, qid in enumerate(sample_ids, 1):
                qtext = doc_dataset.queries[qid][:60] + "..." if len(doc_dataset.queries[qid]) > 60 else doc_dataset.queries[qid]
                print(f"    {i}. ID={qid}: {qtext}")

        # Update test_query_ids to only valid ones
        test_query_ids = valid_query_ids

        if not test_query_ids:
            print("\n  ✗ No valid query IDs to test! Exiting.")
            return

        # Save test query details
        test_queries_csv = output_dir / "test_query_details.csv"
        print(f"\n  Saving test query details to {test_queries_csv}...")
        with open(test_queries_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['query_id', 'query_text', 'num_relevant_docs', 'relevant_doc_ids'])
            for qid in test_query_ids:
                qtext = doc_dataset.queries[qid]
                relevant_docs = doc_dataset.get_relevant_docs(qid)
                writer.writerow([qid, qtext, len(relevant_docs), '|'.join(relevant_docs)])
        print(f"  ✓ Saved details for {len(test_query_ids)} test queries")

    # Print statistics about queries and documents
    print(f"\n  Dataset Statistics:")
    print(f"    Total queries: {len(doc_dataset.queries)}")
    print(f"    Total documents: {len(doc_dataset.corpus)}")
    print(f"    Total qrels: {len(doc_dataset.qrels)}")

    # Count queries that have qrels (this is what training uses!)
    queries_with_qrels = [qid for qid in doc_dataset.queries.keys() if qid in doc_dataset.qrels]
    print(f"    Queries with qrels (used in training): {len(queries_with_qrels)}")

    # Show sample corpus IDs
    sample_corpus_ids = list(doc_dataset.corpus.keys())[:10]
    print(f"\n  Sample corpus IDs (first 10):")
    for i, cid in enumerate(sample_corpus_ids, 1):
        print(f"    {i}. {cid} (type: {type(cid).__name__})")

    # Show sample queries with qrels
    print(f"\n  Sample queries WITH qrels (these are used in training, first 10):")
    for i, qid in enumerate(queries_with_qrels[:10], 1):
        qtext = doc_dataset.queries[qid][:60] + "..." if len(doc_dataset.queries[qid]) > 60 else doc_dataset.queries[qid]
        num_relevant = len(doc_dataset.get_relevant_docs(qid))
        print(f"    {i}. ID={qid}: {qtext} ({num_relevant} relevant docs)")

    # Step 2: Initialize retriever (same as training)
    print(f"\n[STEP 2] Initializing {retriever_type.upper()} retriever...")

    if retriever_type == "faiss":
        if faiss_index_path is None:
            faiss_index_path = f"{beir_dataset_path}/faiss/faiss_index.faiss"
        if faiss_id_mapping_path is None:
            faiss_id_mapping_path = f"{beir_dataset_path}/faiss/id_mapping.pkl"

        print(f"  Index path: {faiss_index_path}")
        print(f"  ID mapping path: {faiss_id_mapping_path}")

        # Check if ID mapping exists
        if Path(faiss_id_mapping_path).exists():
            with open(faiss_id_mapping_path, 'rb') as f:
                id_mapping = pickle.load(f)
            print(f"  ✓ ID mapping loaded: {len(id_mapping)} entries")
            print(f"\n  Sample ID mapping (first 10):")
            for i in range(min(10, len(id_mapping))):
                print(f"    Index {i} -> Doc ID: {id_mapping[i]} (type: {type(id_mapping[i]).__name__})")
        else:
            print(f"  ✗ ID mapping not found at {faiss_id_mapping_path}")
            id_mapping = None

        retriever = FaissRetriever(
            faiss_index_path=faiss_index_path,
            embedding_model=embedding_model,
            id_mapping_path=faiss_id_mapping_path,
            device=device,
            index_device="cpu",
            embedding_mode="local",
            max_seq_len=512,
            verbose=True
        )

    elif retriever_type == "bm25":
        if bm25_index_path is None:
            bm25_index_path = f"{beir_dataset_path}/bm25/bm25_index"
        if bm25_id_mapping_path is None:
            bm25_id_mapping_path = f"{beir_dataset_path}/bm25/id_mapping.pkl"

        print(f"  Index path: {bm25_index_path}")
        print(f"  ID mapping path: {bm25_id_mapping_path}")

        # Check if ID mapping exists
        if Path(bm25_id_mapping_path).exists():
            with open(bm25_id_mapping_path, 'rb') as f:
                id_mapping = pickle.load(f)
            print(f"  ✓ ID mapping loaded: {len(id_mapping)} entries")
            print(f"\n  Sample ID mapping (first 10):")
            for i in range(min(10, len(id_mapping))):
                print(f"    Index {i} -> Doc ID: {id_mapping[i]} (type: {type(id_mapping[i]).__name__})")
        else:
            print(f"  ✗ ID mapping not found at {bm25_id_mapping_path}")
            id_mapping = None

        retriever = Bm25Retriever(
            index_path=bm25_index_path,
            id_mapping_path=bm25_id_mapping_path,
            verbose=True
        )
    else:
        raise ValueError(f"Unknown retriever_type: {retriever_type}")

    print(f"  ✓ Retriever initialized")
    print(f"  ✓ Index size: {retriever.get_index_size()} documents")

    # Step 3: Test with specific queries
    if test_query_ids is None:
        # Use first 5 queries as default
        test_query_ids = list(doc_dataset.queries.keys())[:5]

    print(f"\n[STEP 3] Testing retrieval with {len(test_query_ids)} queries...")

    for query_idx, query_id in enumerate(test_query_ids, 1):
        print("\n" + "=" * 100)
        print(f"TEST QUERY {query_idx}/{len(test_query_ids)}")
        print("=" * 100)

        # Get query text
        query_text = doc_dataset.queries.get(query_id, None)
        if query_text is None:
            print(f"  ✗ Query ID '{query_id}' not found in dataset!")
            continue

        print(f"  Query ID: {query_id}")
        print(f"  Query Text: {query_text}")

        # Get ground truth relevant docs
        relevant_docs = doc_dataset.get_relevant_docs(query_id)
        print(f"  Ground Truth Relevant Docs: {relevant_docs}")

        # Perform search (same as training)
        print(f"\n  Performing search (k={k}, nprobe={nprobe})...")
        scores, indices = retriever.search(
            [query_text],
            k=k,
            nprobe=nprobe,
            batch_size=256,
            search_batch_size=256
        )

        print(f"  ✓ Search completed")
        print(f"    Raw indices shape: {indices.shape}")
        print(f"    Raw scores shape: {scores.shape}")
        print(f"    Sample raw indices (first 5): {indices[0][:5]}")

        # Map indices to document IDs (same as training)
        print(f"\n  Mapping indices to document IDs...")
        retrieved_doc_ids = retriever.map_indices_to_ids(indices)
        print(f"    Retrieved doc IDs shape: {retrieved_doc_ids.shape}")
        print(f"    Retrieved doc IDs (first 5): {retrieved_doc_ids[0][:5]}")
        print(f"    Retrieved doc IDs types: {[type(x).__name__ for x in retrieved_doc_ids[0][:5]]}")

        # Check if docs exist in corpus
        print(f"\n  Checking if retrieved docs exist in corpus...")
        docs_found = 0
        docs_missing = 0

        for rank, doc_id in enumerate(retrieved_doc_ids[0][:k], 1):
            doc_text = doc_dataset.corpus.get(doc_id, None)

            # Try different type conversions
            if doc_text is None and isinstance(doc_id, (int, np.integer)):
                doc_text = doc_dataset.corpus.get(str(doc_id), None)
                if doc_text is not None:
                    print(f"    [WARNING] Doc {doc_id} found as string '{doc_id}' but not as int")

            if doc_text is None and isinstance(doc_id, str):
                try:
                    doc_text = doc_dataset.corpus.get(int(doc_id), None)
                    if doc_text is not None:
                        print(f"    [WARNING] Doc '{doc_id}' found as int {int(doc_id)} but not as string")
                except ValueError:
                    pass

            score = scores[0][rank - 1]
            is_relevant = str(doc_id) in [str(d) for d in relevant_docs]

            if doc_text is not None:
                docs_found += 1
                status = "✓ FOUND"
                doc_preview = doc_text[:100] + "..." if len(doc_text) > 100 else doc_text
            else:
                docs_missing += 1
                status = "✗ NOT FOUND (N/A)"
                doc_preview = "N/A"

            relevance_marker = "RELEVANT" if is_relevant else "Not relevant"
            print(f"    [{rank}] Doc ID: {doc_id} | Score: {score:.4f} | {relevance_marker} | {status}")
            if rank <= 3:  # Show preview for top 3
                print(f"         Preview: {doc_preview}")

        print(f"\n  Summary:")
        print(f"    Documents found in corpus: {docs_found}/{k}")
        print(f"    Documents missing (N/A): {docs_missing}/{k}")

        # Compute NDCG (same as training)
        print(f"\n  Computing NDCG@{k}...")
        ndcg_scores = doc_dataset.compute_ndcg_batch(
            query_uids=[query_id],
            retrieved_doc_ids_batch=[retrieved_doc_ids[0].tolist()],
            k=k
        )
        print(f"    NDCG@{k}: {ndcg_scores[0]:.4f}")

        if ndcg_scores[0] == 0.0 and len(relevant_docs) > 0:
            print(f"    [WARNING] NDCG is 0.0 but there are {len(relevant_docs)} relevant docs!")
            print(f"    This suggests retrieved doc IDs don't match relevant doc IDs")

            # Debug: Check type mismatch
            print(f"\n  Type mismatch analysis:")
            print(f"    Relevant doc ID types: {[type(x).__name__ for x in relevant_docs[:3]]}")
            print(f"    Retrieved doc ID types: {[type(x).__name__ for x in retrieved_doc_ids[0][:3]]}")

            # Try to find if any relevant docs would match with type conversion
            relevant_set_str = set(str(d) for d in relevant_docs)
            retrieved_set_str = set(str(d) for d in retrieved_doc_ids[0][:k])
            matches = relevant_set_str & retrieved_set_str
            print(f"    Matches after converting to string: {len(matches)}")
            if matches:
                print(f"    Matched IDs: {list(matches)[:5]}")

    print("\n" + "=" * 100)
    print("DEBUGGING COMPLETE")
    print("=" * 100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Debug training retrieval pipeline")
    parser.add_argument("--beir-dataset", type=str, required=True,
                        help="Path to BEIR dataset")
    parser.add_argument("--retriever-type", type=str, default="faiss",
                        choices=["faiss", "bm25"],
                        help="Type of retriever to use")
    parser.add_argument("--faiss-index", type=str, default=None,
                        help="Path to FAISS index file")
    parser.add_argument("--faiss-id-mapping", type=str, default=None,
                        help="Path to FAISS ID mapping pickle file")
    parser.add_argument("--bm25-index", type=str, default=None,
                        help="Path to BM25 index directory")
    parser.add_argument("--bm25-id-mapping", type=str, default=None,
                        help="Path to BM25 ID mapping pickle file")
    parser.add_argument("--embedding-model", type=str,
                        default="Qwen/Qwen3-Embedding-0.6B",
                        help="Embedding model for FAISS")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device for embedding model")
    parser.add_argument("--k", type=int, default=20,
                        help="Number of documents to retrieve")
    parser.add_argument("--nprobe", type=int, default=16,
                        help="Number of clusters to probe (FAISS)")
    parser.add_argument("--query-ids", type=str, nargs="+", default=None,
                        help="Specific query IDs to test (default: first 5)")

    args = parser.parse_args()

    debug_retrieval_pipeline(
        beir_dataset_path=args.beir_dataset,
        retriever_type=args.retriever_type,
        faiss_index_path=args.faiss_index,
        faiss_id_mapping_path=args.faiss_id_mapping,
        bm25_index_path=args.bm25_index,
        bm25_id_mapping_path=args.bm25_id_mapping,
        embedding_model=args.embedding_model,
        device=args.device,
        k=args.k,
        nprobe=args.nprobe,
        test_query_ids=args.query_ids,
    )
