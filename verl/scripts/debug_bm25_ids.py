
import os
import json
from verl.retrieval.engine.bm25_retriever import Bm25Retriever

def debug_bm25():
    index_path = "/home/scur1900/scratch_shared/msmarco/bm25_index/index"
    print(f"Loading index from: {index_path}")
    
    retriever = Bm25Retriever(
        index_path=index_path,
        k1=0.9,
        b=0.4
    )
    
    query = "what is the capital of france"
    print(f"Querying: '{query}'")
    
    scores, doc_ids = retriever.search([query], k=5)
    
    print("\nRetrieval Results:")
    for i, doc_id in enumerate(doc_ids[0]):
        print(f"Rank {i+1}: ID='{doc_id}' (Type: {type(doc_id)}) Score={scores[0][i]}")

    print("\nChecking corpus.jsonl...")
    corpus_path = "/home/scur1900/scratch_shared/msmarco/corpus.jsonl"
    
    corpus_ids = set()
    with open(corpus_path, 'r') as f:
        for i, line in enumerate(f):
            if i >= 10: break
            doc = json.loads(line)
            corpus_ids.add(doc['_id'])
            print(f"Corpus Line {i+1}: ID='{doc['_id']}' (Type: {type(doc['_id'])})")
            
    # Check intersection
    retrieved_set = set(doc_ids[0])
    
    print("\nIntersection Check (vs first 10 corpus items):")
    # This is just a sanity check, likely no intersection with top 10 but we want to know format
    
    # Let's try to find if the retrieved IDs exist in the file at all (grep)
    first_retrieved_id = doc_ids[0][0]
    print(f"\nChecking if ID '{first_retrieved_id}' exists in {corpus_path} using grep...")
    
    exit_code = os.system(f"grep -m 1 '\"_id\": \"{first_retrieved_id}\"' {corpus_path}")
    
    if exit_code == 0:
        print(f"SUCCESS: Found ID '{first_retrieved_id}' in corpus file.")
    else:
        print(f"FAILURE: ID '{first_retrieved_id}' NOT found in corpus file.")

if __name__ == "__main__":
    debug_bm25()
