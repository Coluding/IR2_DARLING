from verl.utils.prompt_extension.base_prompt_extension import BasePromptExtender


class RewritePromptExtender(BasePromptExtender):
    _REWRITE_SYSTEM_PROMPT = "You are a query rewriting assistant. Your task is to rewrite user queries to make them more effective for document retrieval. DO NOT OUTPUT ANY REASONING, ONLY ONE REWRITTEN QUERY"
    _REWRITE_USER_PROMPT = "Rewrite the following query:"
    _NAME = "rewrite"
    
    def extend_prompt(self, prompt: str) -> str:
        return [
            {"role": "system", "content": self._REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": self._REWRITE_USER_PROMPT + "\n" + prompt}
        ]

    def __repr__(self) -> str:
        return f"RewritePromptExtender: {self._REWRITE_SYSTEM_PROMPT}\n{self._REWRITE_USER_PROMPT}"

class SemanticRewritePromptExtender(BasePromptExtender):
    _NAME = "semantic_rewrite"

    _REWRITE_SYSTEM_PROMPT = (
        "You are an expert in semantic query reformulation. Enhance the query using "
        "meaningful concepts and synonyms. Consider generating several candidates "
        "if helpful. Only return the rewritten queries with "
        "no explanations, no lists, and no additional text. Be creative and add menaingful extensions.."
    )
    _REWRITE_USER_PROMPT = "Rewrite the following query in a semantically enriched way. Only return the extended query. The existing query is:"

    _NAME = "semantic"

    def extend_prompt(self, prompt: str) -> str:
        return [
            {"role": "system", "content": self._REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": self._REWRITE_USER_PROMPT + "\n" + prompt},
        ]

    def __repr__(self) -> str:
        return f"SemanticRewritePromptExtender: {self._REWRITE_SYSTEM_PROMPT}\n{self._REWRITE_USER_PROMPT}"


class MinimalRewritePromptExtender(BasePromptExtender):
    _NAME = "minimal_rewrite"

    _REWRITE_SYSTEM_PROMPT = (
        "Rewrite the user's query to optimize its effectiveness for a retrieval system. The rewritten version must: \n "
        "Preserve the original meaning and reflect the user's intent without introducing new goals. \n "
        "Be precise, unambiguous, and easy to understand. \n "
        "Enrich the query with relevant contextual detail when appropriate, using general knowledge to clarify concepts or disambiguate terms. \n "
        "Avoid unnecessary repetition of words or phrases. \n "
        "Focus on producing a formulation that helps an off-the-shelf retriever return the most relevant documents. \n "
        "Produce ONLY the rewritten query"
    )
    _REWRITE_USER_PROMPT = "Query:"
    _NAME = "minimal"

    def extend_prompt(self, prompt: str) -> str:
        return [
            {"role": "system", "content": self._REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": self._REWRITE_USER_PROMPT + "\n" + prompt},
        ]

    def __repr__(self) -> str:
        return f"MinimalRewritePromptExtender: {self._REWRITE_SYSTEM_PROMPT}\n{self._REWRITE_USER_PROMPT}"


class HallucinationExploiterPromptExtender(BasePromptExtender):
    _NAME = "hallucination_rewrite"

    _REWRITE_SYSTEM_PROMPT = (
        "You are generating a hypothetical document (sentence) for search retrieval purposes."
        "Given the user query, write a concise, factual-sounding sentence that would be highly relevant to answering the query."
        "The sentence is hypothetical and does NOT need to be factually correct."
        "Do NOT mention that the sentence is hypothetical."
        "Do NOT cite sources."
         "Answer the user directly and very briefly (ONE sentence. 15 words max.)."
        "Write in an informative, neutral tone, like a textbook, technical note, or reference article."
        "Focus on concepts, terminology, and explanations likely to appear in relevant documents."
        "Produce ONLY the new sentence"
    )
    _REWRITE_USER_PROMPT = "Query:"
    _NAME = "hallucination"

    def extend_prompt(self, prompt: str) -> str:
        return [
            {"role": "system", "content": self._REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": self._REWRITE_USER_PROMPT + "\n" + prompt},
        ]

    def __repr__(self) -> str:
        return f"HallucinationExploiterPromptExtender: {self._REWRITE_SYSTEM_PROMPT}\n{self._REWRITE_USER_PROMPT}"



class ContextAwareRewritePromptExtender(BasePromptExtender):
    REWRITE_SYSTEM_PROMPT = (
        "Rewrite the query to be clearer, more specific, and more effective for retrieval. "
        "If the input is complex, you may consider multiple rewrite options."
        "Only return the rewritten queries with "
        "no explanations, no lists, and no additional text. Be creative and add menaingful extensions."    )
    _REWRITE_USER_PROMPT = "Rewrite the following query in a more context-aware way:"
    _NAME = "context_aware"

    def extend_prompt(self, prompt: str) -> str:
        return [
            {"role": "system", "content": self._REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": self._REWRITE_USER_PROMPT + "\n" + prompt},
        ]

    def __repr__(self) -> str:
        return f"ContextAwareRewritePromptExtender: {self._REWRITE_SYSTEM_PROMPT}\n{self._REWRITE_USER_PROMPT}"

class BM25RewritePromptExtender(BasePromptExtender):
    _REWRITE_SYSTEM_PROMPT = (
        "Do one rewrite of the query optimized for BM25 retrieval. Produce a keyword-rich version "
        "with relevant synonyms. Only return the rewritten queries with  no explanations, no lists, and no additional text."
        "Be creative and add menaingful extensions. "
    )
    _REWRITE_USER_PROMPT = (
        "Rewrite the following query as BM25-optimized keywords:"
    )
    _NAME = "bm25"

    def extend_prompt(self, prompt: str) -> str:
        return [
            {"role": "system", "content": self._REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": self._REWRITE_USER_PROMPT + "\n" + prompt},
        ]

    def __repr__(self) -> str:
        return f"BM25RewritePromptExtender: {self._REWRITE_SYSTEM_PROMPT}\n{self._REWRITE_USER_PROMPT}"

class DenseVectorRewritePromptExtender(BasePromptExtender):
    _REWRITE_SYSTEM_PROMPT = (
        "Rewrite the query for dense vector semantic search. Make it explicit, unambiguous, "
        "and semantically rich. If helpful, consider multiple internal rewrites. Only return the rewritten queries with "
        "no explanations, no lists, and no additional text. Be creative and add menaingful extensions."
    )
    _REWRITE_USER_PROMPT = (
        "Rewrite the following query for improved semantic embedding quality:"
    )
    _NAME = "dense_vector"

    def extend_prompt(self, prompt: str) -> str:
        return [
            {"role": "system", "content": self._REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": self._REWRITE_USER_PROMPT + "\n" + prompt},
        ]

    def __repr__(self) -> str:
        return f"DenseVectorRewritePromptExtender: {self._REWRITE_SYSTEM_PROMPT}\n{self._REWRITE_USER_PROMPT}"


class NoOpPromptExtender(BasePromptExtender):
    _NAME = "noop_rewrite"

    _REWRITE_SYSTEM_PROMPT = (
        "Return the query exactly as given. Do not modify it. ONLY return the query text."
    )
    _REWRITE_USER_PROMPT = "Query:"

    def extend_prompt(self, prompt: str):
        return [
            {"role": "system", "content": self._REWRITE_SYSTEM_PROMPT},
            {"role": "user", "content": self._REWRITE_USER_PROMPT + "\n" + prompt},
        ]

    def __repr__(self) -> str:
        return f"NoOpPromptExtender: {self._REWRITE_SYSTEM_PROMPT}\n{self._REWRITE_USER_PROMPT}"
