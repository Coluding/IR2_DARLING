#!/usr/bin/env python3
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from verl.retrieval.engine.retriever import FaissRetriever
from verl.retrieval.engine.document_dataset import BeirAdapter

def validate_setup(beir_dataset_path: str, faiss_index_path: str, faiss_id_mapping_path: str):
    print("="*80)
    print("VALIDATING TRAINING SETUP")
    print("="*80)

    print(f"\n1. Loading BEIR dataset from: {beir_dataset_path}")
    adapter = BeirAdapter(beir_dataset_path, split="train")
    doc_dataset = adapter.to_unified()
    print(f"   ✓ Loaded {len(doc_dataset.corpus)} documents")
    print(f"   ✓ Loaded {len(doc_dataset.queries)} queries")

    print(f"\n2. Loading FAISS index from: {faiss_index_path}")
    retriever = FaissRetriever(
        faiss_index_path=faiss_index_path,
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        id_mapping_path=faiss_id_mapping_path,
        device="cuda",
        verbose=False
    )
    print(f"   ✓ Index loaded with {retriever.get_index_size()} documents")

    print(f"\n3. Checking ID type consistency")
    sample_corpus_id = next(iter(doc_dataset.corpus.keys()))
    sample_mapping_id = retriever.id_mapping[0]
    print(f"   Corpus key type: {type(sample_corpus_id)} = {sample_corpus_id}")
    print(f"   ID mapping type: {type(sample_mapping_id)} = {sample_mapping_id}")

    if type(sample_corpus_id) != type(sample_mapping_id):
        print(f"   ✗ TYPE MISMATCH! This will cause training failure.")
        return False
    print(f"   ✓ Types match")

    print(f"\n4. Testing retrieval")
    test_qid = list(doc_dataset.queries.keys())[0]
    test_query = doc_dataset.queries[test_qid]
    print(f"   Query: {test_query[:100]}")

    scores, indices = retriever.search([test_query], k=10, nprobe=8)
    doc_ids = retriever.map_indices_to_ids(indices)[0]

    found = sum(1 for d in doc_ids if d in doc_dataset.corpus)
    print(f"   Retrieved 10 docs, {found}/10 found in corpus")

    if found < 10:
        print(f"   ✗ CORPUS MISMATCH! Index and dataset don't match.")
        return False
    print(f"   ✓ All retrieved documents found in corpus")

    print(f"\n5. Computing NDCG")
    ndcg = doc_dataset.compute_ndcg_batch([test_qid], [doc_ids.tolist()], k=10)[0]
    print(f"   NDCG@10 = {ndcg:.4f}")

    if ndcg == 0.0:
        print(f"   ⚠ NDCG is 0 - might indicate no relevant docs or qrels issue")
    else:
        print(f"   ✓ NDCG > 0, setup looks good!")

    print("\n" + "="*80)
    print("VALIDATION COMPLETE")
    print("="*80)
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--beir-dataset", required=True)
    parser.add_argument("--faiss-index", required=True)
    parser.add_argument("--faiss-id-mapping", required=True)
    args = parser.parse_args()

    success = validate_setup(args.beir_dataset, args.faiss_index, args.faiss_id_mapping)
    sys.exit(0 if success else 1)
