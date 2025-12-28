
import os
import sys
from beir.datasets.data_loader import GenericDataLoader

def debug_corpus():
    data_path = "/home/scur1900/scratch_shared/msmarco"
    split = "train"
    print(f"Loading corpus from: {data_path} (split={split})")
    
    try:
        corpus, queries, qrels = GenericDataLoader(data_path).load(split=split)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    print(f"Corpus size: {len(corpus)}")
    print(f"Queries size: {len(queries)}")
    print(f"Qrels size: {len(qrels)}")
    
    target_id = "7295885"
    print(f"\nChecking for target ID: '{target_id}'")
    
    if target_id in corpus:
        print(f"SUCCESS: Found '{target_id}' in corpus.")
        print(f"Content: {corpus[target_id]}")
    else:
        print(f"FAILURE: '{target_id}' NOT found in corpus.")
        
    # Check first few IDs
    print("\nFirst 5 Corpus IDs:")
    for i, doc_id in enumerate(list(corpus.keys())[:5]):
        print(f"  {doc_id}")

if __name__ == "__main__":
    debug_corpus()
