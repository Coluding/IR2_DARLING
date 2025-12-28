from collections import defaultdict
import os
import torch
from verl import DataProto

from verl.retrieval.engine.retriever import FaissRetriever
from verl.retrieval.engine.faiss_client import FaissClient
from verl.retrieval.engine.bm25_retriever import Bm25Retriever
from verl.retrieval.engine.base_retriever import BaseRetriever
from verl.retrieval.engine.document_dataset import UnifiedDataset, BeirAdapter
from FlagEmbedding import FlagReranker


class RetrievalRewardManager:
    """
    Reward manager for retrieval tasks supporting both FAISS and BM25.
    Supports NDCG, Recall, Precision, and Hit metrics.
    """

    def __init__(
        self,
        tokenizer,
        num_examine,
        compute_score,
        reward_fn_key="data_source",
        retriever_type="faiss",
        faiss_index_path=None,
        embedding_model="Qwen/Qwen3-Embedding-0.6B",
        embedding_mode="local",
        vllm_server_url=None,
        bm25_index_path=None,
        bm25_k1=0.9,
        bm25_b=0.4,
        bm25_num_threads=None,
        id_mapping_path=None,
        beir_dataset_path=None,
        qrels_file="qrels/train.tsv",
        quality_method="ndcg",
        k=10,
        device="cuda",
        faiss_device="cpu",
        nprobe=16,
        encoding_batch_size=256,
        search_batch_size=256,
        use_faiss_server=False,
        faiss_server_url=None,
        **kwargs
    ):
        """
        Initialize retrieval reward manager.

        Args:
            tokenizer: Tokenizer for decoding responses
            num_examine: Number of examples to print during training
            compute_score: Reward computation function (not used)
            reward_fn_key: Key to access data source in non_tensor_batch
            retriever_type: Type of retriever ('faiss' or 'bm25')
            faiss_index_path: Path to FAISS index file (for FAISS retriever)
            embedding_model: HuggingFace model for embeddings (for FAISS retriever)
            bm25_index_path: Path to BM25/Pyserini index directory (for BM25 retriever)
            bm25_k1: BM25 k1 parameter (default: 0.9)
            bm25_b: BM25 b parameter (default: 0.4)
            id_mapping_path: Path to pickle file with ID mapping (optional)
            beir_dataset_path: Path to BEIR dataset directory
            qrels_file: Relative path to qrels file (default: "qrels/train.tsv")
            quality_method: Metric to use ('ndcg', 'recall', 'precision', 'hit', 'reranker')
            k: Top-k for retrieval
            device: Device for embedding model (default: cuda)
            faiss_device: Device for FAISS index (default: cpu)
            nprobe: Number of clusters to probe for FAISS search (default: 16)
            encoding_batch_size: Batch size for embedding encoding (default: 256)
            search_batch_size: Batch size for FAISS index search (default: 256)
            use_faiss_server: Use FastAPI server for FAISS search (default: False)
            faiss_server_url: URL for FAISS server (required if use_faiss_server=True)
        """
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score
        self.reward_fn_key = reward_fn_key
        self.quality_method = tuple(quality_method.split("+"))

        self.reranker_url = kwargs.get("reranker_url", "http://localhost:8000/v1/score")

        self.k = k
        self.device = device
        self.faiss_device = faiss_device
        self.retriever_type = retriever_type.lower()
        self.nprobe = nprobe
        self.encoding_batch_size = encoding_batch_size
        self.search_batch_size = search_batch_size

        if beir_dataset_path is None:
            raise ValueError("beir_dataset_path must be provided")

        print("=" * 80)
        print("Initializing RetrievalRewardManager")
        print("=" * 80)
        print(f"Retriever type: {self.retriever_type}")

        # Initialize retriever based on type
        if self.retriever_type == "faiss":
            if use_faiss_server:
                if faiss_server_url is None:
                    raise ValueError("faiss_server_url must be provided when use_faiss_server=True")

                print(f"Using FAISS server mode: {faiss_server_url}")
                self.retriever = FaissClient(
                    server_url=faiss_server_url,
                    id_mapping_path=id_mapping_path,
                    timeout=300.0,
                    verbose=True
                )
            else:
                if faiss_index_path is None:
                    raise ValueError("faiss_index_path must be provided for local FAISS retriever")

                print(f"Using local FAISS retriever")
                self.retriever = FaissRetriever(
                    faiss_index_path=faiss_index_path,
                    embedding_model=embedding_model,
                    id_mapping_path=id_mapping_path,
                    device=device,
                    index_device=faiss_device,
                    embedding_mode=embedding_mode,
                    vllm_server_url=vllm_server_url,
                    max_seq_len=512,
                    verbose=True
                )

        elif self.retriever_type == "bm25":
            if bm25_index_path is None:
                raise ValueError("bm25_index_path must be provided for BM25 retriever")

            self.retriever = Bm25Retriever(
                index_path=bm25_index_path,
                k1=bm25_k1,
                b=bm25_b,
                id_mapping_path=id_mapping_path,
                num_threads=bm25_num_threads,
                verbose=True
            )

        else:
            raise ValueError(f"Unknown retriever_type: {retriever_type}. Must be 'faiss' or 'bm25'")

        adapter = BeirAdapter(data_path=beir_dataset_path, split="train")
        self.doc_dataset: UnifiedDataset = adapter.to_unified()

        # Get index document IDs
        index_doc_ids = set(self.retriever.id_mapping)


        # Count queries whose relevant docs are ALL in the index
        queries_with_qrels = [qid for qid in self.doc_dataset.queries.keys() if qid in self.doc_dataset.qrels]
        valid_queries = []
        invalid_queries = []

        for qid in queries_with_qrels:
            relevant_docs = self.doc_dataset.get_relevant_docs(qid)
            # Check if ALL relevant docs are in the index
            if all(doc_id in index_doc_ids for doc_id in relevant_docs):
                valid_queries.append(qid)
            else:
                invalid_queries.append(qid)

        print(f"\nDATASET STATISTICS:")
        print(f"  Total queries in dataset: {len(self.doc_dataset.queries)}")
        print(f"  Total documents in corpus: {len(self.doc_dataset.corpus)}")
        print(f"  Queries with qrels: {len(queries_with_qrels)}")
        print(f"  Documents in index: {len(index_doc_ids)}")
        print(f"\nTRAINING COMPATIBILITY:")
        print(f"  ✓ Valid queries (all relevant docs in index): {len(valid_queries)}")
        print(f"  ✗ Invalid queries (some relevant docs missing): {len(invalid_queries)}")

        coverage_pct = (len(valid_queries) / len(queries_with_qrels) * 100) if queries_with_qrels else 0
        print(f"  Coverage: {coverage_pct:.1f}%")

        if len(invalid_queries) > 0:
            print(f"\n⚠ WARNING: {len(invalid_queries)} queries have relevant docs NOT in the index!")
            print(f"  This will cause NDCG=0 for these queries during training.")
            print(f"  Sample invalid query IDs: {invalid_queries[:10]}")

        print(f"\nRETRIEVAL CONFIGURATION:")
        print(f"  Quality reward: {quality_method}@{k}")
        print(f"  Index size: {self.retriever.get_index_size()} documents")
        if self.retriever_type == "faiss":
            print(f"  FAISS Performance Settings:")
            print(f"    - nprobe: {self.nprobe} (lower=faster)")
            print(f"    - encoding_batch_size: {self.encoding_batch_size}")
            print(f"    - faiss_device: {self.faiss_device}")

        if hasattr(self.retriever, 'id_mapping') and self.retriever.id_mapping is not None:
            sample_mapping_id = self.retriever.id_mapping[0]
            sample_corpus_id = next(iter(self.doc_dataset.corpus.keys()))

            print(f"\nTYPE SAFETY CHECK:")
            print(f"  ID mapping type: {type(sample_mapping_id)} (value: {sample_mapping_id})")
            print(f"  Corpus key type: {type(sample_corpus_id)} (value: {sample_corpus_id})")

            if type(sample_mapping_id) != type(sample_corpus_id):
                raise TypeError(
                    f"ID type mismatch detected!\n"
                    f"  FAISS id_mapping returns: {type(sample_mapping_id)}\n"
                    f"  Corpus keys are: {type(sample_corpus_id)}\n"
                    f"This will cause all retrievals to return 'N/A' and NDCG=0."
                )

            # Check intersection between corpus IDs and mapping IDs
            mapping_id_set = set(self.retriever.id_mapping) if hasattr(self.retriever, 'id_mapping') else set()
            corpus_id_set = set(self.doc_dataset.corpus.keys())
            
            print(f"\nCORPUS AND MAPPING ID INTERSECTION CHECK:")
            print(f"  Mapping IDs: {len(mapping_id_set)}")
            print(f"  Corpus IDs: {len(corpus_id_set)}")
            
            intersection = mapping_id_set & corpus_id_set
            mapping_not_in_corpus = mapping_id_set - corpus_id_set
            corpus_not_in_mapping = corpus_id_set - mapping_id_set
            
            print(f"  Intersection (IDs in both): {len(intersection)}")
            print(f"  Mapping IDs NOT in corpus: {len(mapping_not_in_corpus)}")
            print(f"  Corpus IDs NOT in mapping: {len(corpus_not_in_mapping)}")
            
            if len(mapping_id_set) > 0:
                intersection_coverage = (len(intersection) / len(mapping_id_set)) * 100
                print(f"  Intersection coverage: {intersection_coverage:.1f}% of mapping IDs")
            
            if len(corpus_id_set) > 0:
                corpus_coverage = (len(intersection) / len(corpus_id_set)) * 100
                print(f"  Corpus coverage: {corpus_coverage:.1f}% of corpus IDs")
            
            if len(mapping_not_in_corpus) > 0:
                print(f"\n  ⚠ WARNING: {len(mapping_not_in_corpus)} mapping IDs not found in corpus")
                print(f"    Sample IDs: {list(mapping_not_in_corpus)[:10]}")
            
            if len(corpus_not_in_mapping) > 0:
                print(f"\n  ⚠ WARNING: {len(corpus_not_in_mapping)} corpus IDs not in mapping")
                print(f"    Sample IDs: {list(corpus_not_in_mapping)[:10]}")
            
            if len(intersection) == 0:
                raise ValueError(
                    f"CRITICAL: Zero intersection between mapping IDs and corpus IDs!\n"
                    f"  Mapping IDs: {len(mapping_id_set)}\n"
                    f"  Corpus IDs: {len(corpus_id_set)}\n"
                    f"  This indicates the index and dataset are completely incompatible.\n"
                    f"  Index path: {faiss_index_path if self.retriever_type == 'faiss' else bm25_index_path}\n"
                    f"  Dataset path: {beir_dataset_path}"
                )

            test_query_id = list(self.doc_dataset.queries.keys())[0]
            test_query_text = self.doc_dataset.queries[test_query_id]
            scores, indices = self.retriever.search([test_query_text], k=5, nprobe=self.nprobe)
            test_doc_ids = self.retriever.map_indices_to_ids(indices)[0]

            missing_docs = [doc_id for doc_id in test_doc_ids if doc_id not in self.doc_dataset.corpus]
            if missing_docs:
                raise ValueError(
                    f"CRITICAL: {len(missing_docs)}/5 retrieved documents NOT in corpus!\n"
                    f"  Missing doc IDs: {missing_docs}\n"
                    f"  This indicates index was built from different dataset than beir_dataset_path.\n"
                    f"  Index path: {faiss_index_path if self.retriever_type == 'faiss' else bm25_index_path}\n"
                    f"  Dataset path: {beir_dataset_path}"
                )

            print(f"  ✓ Type safety check PASSED")
            print(f"  ✓ Intersection check PASSED")
            print(f"  ✓ Sample retrieval check PASSED (5/5 docs found in corpus)")

        else:
            raise ValueError(f"id mapping from dataset is None. This cannot be.")

        print("=" * 80)
        print()

        # Print 5 random queries with their relevant documents if DEBUG_LOG is set
        debug_log = os.environ.get("DIV_DEBUG_LOG", os.environ.get("DEBUG_LOG", "0")) == "1"
        if debug_log and len(self.doc_dataset.qrels) > 0:
            import random
            print("\n" + "=" * 100)
            print("DEBUG: SAMPLE QUERIES AND RELEVANT DOCUMENTS (Pre-Training)")
            print("=" * 100)

            # Sample 5 random queries (or fewer if dataset is small)
            num_samples = min(5, len(self.doc_dataset.queries))
            sample_query_ids = random.sample(list(self.doc_dataset.queries.keys()), num_samples)

            for idx, query_id in enumerate(sample_query_ids, 1):
                query_text = self.doc_dataset.queries[query_id]
                relevant_docs = self.doc_dataset.get_relevant_docs(query_id)

                print(f"\n{'-' * 100}")
                print(f"Sample Query {idx}/{num_samples}")
                print(f"{'-' * 100}")
                print(f"Query ID: {query_id}")
                print(f"Query Text: {query_text}")
                print(f"\nNumber of Relevant Documents: {len(relevant_docs)}")

                if relevant_docs:
                    print(f"\nRelevant Document IDs: {relevant_docs}")
                    print(f"\nRelevant Document Content:")
                    for doc_idx, doc_id in enumerate(relevant_docs[:5], 1):  # Show up to 5 relevant docs
                        doc_text = self.doc_dataset.corpus.get(doc_id, "N/A")
                        # Show more text for pre-training inspection (500 chars)
                        doc_text_truncated = doc_text[:500] + "..." if len(doc_text) > 500 else doc_text
                        print(f"  [Relevant {doc_idx}] Doc ID: {doc_id}")
                        print(f"      {doc_text_truncated}")
                        print()
                else:
                    print("\nWARNING: No relevant documents found for this query!")

            print("=" * 100)
            print("END OF PRE-TRAINING SAMPLE QUERIES")
            print("=" * 100 + "\n")

    def verify(self, data):
        """
        Extract and decode responses, then compute retrieval rewards.

        Args:
            data: DataProto object

        Returns:
            List of reward scores
        """
        prompt_ids = data.batch["prompts"]
        response_ids = data.batch["responses"]
        attention_mask = data.batch["attention_mask"]

        query_ids = data.non_tensor_batch.get("query_id", data.non_tensor_batch.get("uid"))

        prompt_len = prompt_ids.shape[-1]
        valid_response_lengths = attention_mask[:, prompt_len:].sum(dim=-1)

        responses_str = []
        # Truncate to max 512 tokens to fit embedding model's context window
        max_embedding_tokens = 512
        for i in range(len(data)):
            valid_len = valid_response_lengths[i]
            valid_response_ids = response_ids[i][:valid_len]
            # Truncate to max embedding tokens
            if len(valid_response_ids) > max_embedding_tokens:
                valid_response_ids = valid_response_ids[:max_embedding_tokens]
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            responses_str.append(response_str)

        scores, indices = self.retriever.search(
            responses_str,
            k=self.k,
            nprobe=self.nprobe,
            batch_size=self.encoding_batch_size,
            search_batch_size=self.search_batch_size
        )
        retrieved_doc_ids = self.retriever.map_indices_to_ids(indices)

        rewards = self.doc_dataset.compute_rewards_batch(
            query_uids=query_ids,
            retrieved_doc_ids_batch=retrieved_doc_ids.tolist(),
            method=self.quality_method,
            k=self.k,
            reranker_url=self.reranker_url,
        )


        # DIV_DEBUG_LOG is the primary flag for diversity-specific debugging
        # Falls back to DEBUG_LOG for backward compatibility
        debug_log = os.environ.get("DIV_DEBUG_LOG", os.environ.get("DEBUG_LOG", "0")) == "1"
        if debug_log:
            print("\n" + "=" * 100)
            print("DEBUG: RETRIEVAL REWARD COMPUTATION")
            print("=" * 100)

            print(f"Query IDs in batch: {query_ids}")
            print()

            missing_qids = []
            for qid in query_ids:
                if qid not in self.doc_dataset.queries:
                    missing_qids.append(qid)

            if missing_qids:
                print(f"\nWARNING: {len(missing_qids)}/{len(query_ids)} query IDs not found in BEIR dataset!")
                print(f"Missing query IDs (first 5): {missing_qids[:5]}")
                print(f"\nAvailable query IDs in BEIR dataset (first 10):")
                available_qids = list(self.doc_dataset.queries.keys())[:10]
                for qid in available_qids:
                    print(f"  - {qid}")
                print(f"\nTotal queries in BEIR dataset: {len(self.doc_dataset.queries)}")

            for i in range(len(data)):
                query_id = query_ids[i]
                response_str = responses_str[i]
                retrieved_docs = (
                    retrieved_doc_ids[i].tolist() if hasattr(retrieved_doc_ids[i], "tolist") else retrieved_doc_ids[i]
                )
                reward = rewards[i]

                original_query = self.doc_dataset.queries.get(query_id, "N/A")
                relevant_docs = self.doc_dataset.get_relevant_docs(query_id)

                print(f"\n{'-' * 100}")
                print(f"Sample {i + 1}/{len(data)}")
                print(f"{'-' * 100}")
                print(f"Query ID: {query_id}")

                if original_query == "N/A":
                    print(f"WARNING: Query ID '{query_id}' not found in BEIR dataset!")

                print(f"\nOriginal Query: {original_query}")
                print(f"\nGenerated Response (Rewritten Query):")
                print(f"  {response_str}")
                print(f"\nRetrieved Documents (Top-{self.k}):")

                for rank, doc_id in enumerate(retrieved_docs[: self.k], 1):
                    doc_text = self.doc_dataset.corpus.get(doc_id, "N/A")
                    doc_text_truncated = doc_text[:200] + "..." if len(doc_text) > 200 else doc_text
                    is_relevant = "RELEVANT" if doc_id in relevant_docs else "Not relevant"
                    # Get retrieval score for this document
                    doc_score = scores[i][rank - 1] if rank - 1 < len(scores[i]) else 0.0
                    print(f"  [{rank}] {doc_id} {is_relevant} (score: {doc_score:.4f})")
                    print(f"      {doc_text_truncated}")

                print(
                    f"\nGround Truth Relevant Docs: {relevant_docs[:10]}" + ("..." if len(relevant_docs) > 10 else "")
                )
                print(f"Num Relevant Docs: {len(relevant_docs)}")

                # Print ground truth document content
                if relevant_docs:
                    print(f"\nGround Truth Document Content:")
                    for gt_idx, gt_doc_id in enumerate(relevant_docs[:5], 1):  # Show up to 5 ground truth docs
                        gt_doc_text = self.doc_dataset.corpus.get(gt_doc_id, "N/A")
                        gt_doc_text_truncated = gt_doc_text[:400] + "..." if len(gt_doc_text) > 400 else gt_doc_text
                        print(f"  [GT {gt_idx}] {gt_doc_id}")
                        print(f"      {gt_doc_text_truncated}")
                        print()
                print(f"\n{self.quality_method}@{self.k} Reward: {reward:.4f}")

            print("\n" + "=" * 100)
            print(f"Batch Summary: {len(data)} samples, Mean Reward: {sum(rewards) / len(rewards):.4f}")
            if missing_qids:
                print(f"{len(missing_qids)} samples had missing query IDs and received 0.0 reward")
            print("=" * 100 + "\n")

        return rewards

    def __call__(self, data: DataProto, return_dict=False):
        """
        Main entry point for reward computation.

        Args:
            data: DataProto object containing batch data
            return_dict: Whether to return dict with extra info

        Returns:
            Reward tensor or dict with reward_tensor and reward_extra_info
        """
        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        prompt_ids = data.batch["prompts"]
        prompt_len = prompt_ids.shape[-1]
        attention_mask = data.batch["attention_mask"]
        valid_response_lengths = attention_mask[:, prompt_len:].sum(dim=-1)
        data_sources = data.non_tensor_batch.get(self.reward_fn_key, ["retrieval"] * len(data))

        scores = self.verify(data)
        rewards = []
        already_printed = {}

        for i in range(len(data)):
            length = valid_response_lengths[i].item()
            reward = scores[i]
            rewards.append(reward)
            reward_tensor[i, length - 1] = reward

            data_source = data_sources[i]
            if already_printed.get(data_source, 0) < self.num_examine:
                response_str = self.tokenizer.decode(data.batch["responses"][i][:length], skip_special_tokens=True)
                prompt_str = self.tokenizer.decode(data.batch["prompts"][i], skip_special_tokens=True)
                uid_val = data.non_tensor_batch["uid"][i]

                print("=" * 80)
                print(f"Retrieval Reward Example - {data_source}")
                print(f"UID: {uid_val}")
                print(f"[prompt] {prompt_str[:200]}...")
                print(f"[response] {response_str[:200]}...")
                print(f"[{self.quality_method}@{self.k}] {reward:.4f}")
                print("=" * 80)
                print()

                already_printed[data_source] = already_printed.get(data_source, 0) + 1

        data.batch["acc"] = torch.tensor(rewards, dtype=torch.float32, device=prompt_ids.device)

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        else:
            return reward_tensor
