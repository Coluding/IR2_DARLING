#!/usr/bin/env python3
import sys
import argparse
import pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from verl.retrieval.engine.document_dataset import BeirAdapter

def check_qrels_coverage(beir_dataset_path: str, id_mapping_path: str, split: str = "train"):
    print("="*80)
    print(f"CHECKING QRELS COVERAGE IN INDEX (split={split})")
    print("="*80)

    print(f"\n1. Loading BEIR dataset from: {beir_dataset_path}")
    adapter = BeirAdapter(beir_dataset_path, split=split)
    doc_dataset = adapter.to_unified()
    print(f"   ✓ Loaded {len(doc_dataset.corpus)} documents")
    print(f"   ✓ Loaded {len(doc_dataset.queries)} queries")
    print(f"   ✓ Loaded {len(doc_dataset.qrels)} qrels entries")

    print(f"\n2. Loading ID mapping from: {id_mapping_path}")
    with open(id_mapping_path, 'rb') as f:
        id_mapping = pickle.load(f)

    id_mapping_set = set(id_mapping)
    print(f"   ✓ Index contains {len(id_mapping_set)} documents")
    print(f"   ✓ ID mapping type: {type(id_mapping[0])}")
    print(f"   ✓ Sample IDs: {id_mapping[:5]}")

    corpus_sample_id = next(iter(doc_dataset.corpus.keys()))
    print(f"   ✓ Corpus key type: {type(corpus_sample_id)}")
    print(f"   ✓ Sample corpus ID: {corpus_sample_id}")

    if type(id_mapping[0]) != type(corpus_sample_id):
        print(f"\n   ⚠ TYPE MISMATCH!")
        print(f"     ID mapping: {type(id_mapping[0])}")
        print(f"     Corpus keys: {type(corpus_sample_id)}")
        print(f"   This will cause lookup failures. Converting types for comparison...")
        id_mapping_set = {str(x) for x in id_mapping}

    print(f"\n3. Checking coverage of relevant documents")

    queries_checked = 0
    queries_fully_covered = 0
    queries_partially_covered = 0
    queries_not_covered = 0
    total_relevant_docs = 0
    covered_relevant_docs = 0
    missing_docs_examples = []

    for qid, rel_docs in doc_dataset.qrels.items():
        queries_checked += 1
        total_relevant_docs += len(rel_docs)

        missing_docs = [doc_id for doc_id in rel_docs if doc_id not in id_mapping_set]
        covered = len(rel_docs) - len(missing_docs)
        covered_relevant_docs += covered

        if len(missing_docs) == 0:
            queries_fully_covered += 1
        elif covered > 0:
            queries_partially_covered += 1
        else:
            queries_not_covered += 1

        if missing_docs and len(missing_docs_examples) < 10:
            missing_docs_examples.append({
                'query_id': qid,
                'query_text': doc_dataset.queries.get(qid, 'N/A')[:100],
                'total_relevant': len(rel_docs),
                'missing': len(missing_docs),
                'missing_ids': missing_docs[:5]
            })

    coverage_pct = (covered_relevant_docs / total_relevant_docs * 100) if total_relevant_docs > 0 else 0

    print(f"\n   RESULTS:")
    print(f"   - Total queries checked: {queries_checked}")
    print(f"   - Total relevant documents: {total_relevant_docs}")
    print(f"   - Covered relevant documents: {covered_relevant_docs}")
    print(f"   - Missing relevant documents: {total_relevant_docs - covered_relevant_docs}")
    print(f"   - Coverage: {coverage_pct:.2f}%")
    print(f"\n   QUERY COVERAGE:")
    print(f"   - Fully covered (100%): {queries_fully_covered}")
    print(f"   - Partially covered: {queries_partially_covered}")
    print(f"   - Not covered (0%): {queries_not_covered}")

    if missing_docs_examples:
        print(f"\n4. Examples of queries with missing documents:")
        for i, example in enumerate(missing_docs_examples, 1):
            print(f"\n   Example {i}:")
            print(f"     Query ID: {example['query_id']}")
            print(f"     Query: {example['query_text']}")
            print(f"     Relevant docs: {example['total_relevant']}")
            print(f"     Missing: {example['missing']}")
            print(f"     Missing IDs: {example['missing_ids']}")

    print("\n" + "="*80)
    if coverage_pct == 100.0:
        print("✓ PERFECT COVERAGE - All relevant documents in index!")
    elif coverage_pct > 95.0:
        print("✓ GOOD COVERAGE - Training should work but some queries may have NDCG=0")
    elif coverage_pct > 50.0:
        print("⚠ PARTIAL COVERAGE - Many queries will have suboptimal NDCG")
    else:
        print("✗ POOR COVERAGE - Index and dataset mismatch!")
    print("="*80)

    return coverage_pct >= 95.0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check if all relevant documents in qrels exist in FAISS index"
    )
    parser.add_argument("--beir-dataset", required=True, help="Path to BEIR dataset")
    parser.add_argument("--id-mapping", required=True, help="Path to id_mapping.pkl")
    parser.add_argument("--split", default="train", help="Dataset split (train/dev/test)")
    args = parser.parse_args()

    success = check_qrels_coverage(args.beir_dataset, args.id_mapping, args.split)
    sys.exit(0 if success else 1)
