# Interview Prep — Hybrid Retrieval and Reranking Pipeline

---

## 1-Minute Verbal Script (Memorise This First)

> **Deliver in ~75 seconds. Pause briefly at each "—".**

---

"This project solves a core problem with AI assistants: they can only answer as well as the documents you give them — so retrieval quality directly determines answer quality.

The pipeline has four stages. First, raw documents are cleaned and split into 400-token chunks with a 50-token overlap, so ideas that span a page break still appear intact in at least one chunk.

Second is hybrid search. Most systems use either keyword search or meaning-based search — mine runs both simultaneously. BM25 catches exact terminology, the embedding model catches semantic similarity, and the two ranked lists are merged using Reciprocal Rank Fusion, which rewards documents that ranked well in both systems.

Third, the merged candidates — typically 20 to 40 — pass through a cross-encoder reranker. Unlike the embedding model that scores query and document independently, the cross-encoder reads them together, which gives it much higher precision. The top five go into the prompt.

Fourth, the language model is instructed to answer only from the provided context, cite which chunk supports each claim, and explicitly say it cannot find the answer if it isn't there — eliminating hallucination.

I also built an evaluation framework measuring faithfulness, context recall, and retrieval precision, with curated, synthetic, and adversarial test sets to catch retrieval misses and ranking drift before they reach users."

---

## Q&A Bank

---

### HIGH-LEVEL / OPENING QUESTIONS

**Q: Walk me through this project.**
> Use the verbal script above.

---

**Q: Why did you build this instead of just using LangChain or LlamaIndex?**
> I wanted to understand each component at the implementation level — how chunking affects retrieval, why RRF works, what the cross-encoder is actually doing differently from the bi-encoder. Frameworks abstract all of that. Building it from scratch meant I could instrument every stage, measure latency per component, and make informed decisions about which knobs to tune. I can now use a framework intelligently instead of treating it as a black box.

---

**Q: What problem does this solve that a basic RAG system doesn't?**
> A basic RAG system uses only semantic search. That misses exact keyword matches — product codes, proper nouns, technical terms. It also retrieves documents but doesn't re-rank them, so the most relevant document might be ranked 8th and the model never sees it. My pipeline adds BM25 for keyword coverage, RRF to fuse both ranked lists intelligently, and a cross-encoder reranker to fix the ordering before generation. It also adds explicit faithfulness evaluation so you know when the system is hallucinating.

---

### CHUNKING

**Q: Why 400 tokens with 50-token overlap?**
> 400 tokens is roughly a dense paragraph — enough context to answer most factual questions without padding the prompt with irrelevant information. The 50-token overlap (about 12%) ensures that a sentence straddling two chunks appears intact in at least one of them. Without overlap, a key claim could get split across a boundary and never be retrieved. The values are defaults — you'd tune them per corpus using the evaluation framework.

---

**Q: Why token-based chunking instead of sentence or paragraph splitting?**
> Token count is what actually determines prompt cost and context window usage. A character-based split of 2000 characters might produce 400 tokens for technical text but only 280 for conversational text — the prompt budget is inconsistent. Token-based chunking gives a predictable, measurable chunk size regardless of writing style. I used `tiktoken` with the `cl100k_base` encoding, which is the same tokenizer family used by the models this prompt feeds into.

---

### HYBRID SEARCH AND RRF

**Q: What is Reciprocal Rank Fusion and why did you choose it?**
> RRF scores each document as the sum of `1 / (k + rank)` across all retrieval systems, where k is a smoothing constant — typically 60. A document ranked 1st in BM25 and 1st in vector search gets `1/61 + 1/61 = 0.033`. A document ranked 1st in only one system gets `1/61 = 0.016`. So documents appearing at the top of both lists get rewarded. I chose RRF because it doesn't require the scores from the two systems to be on the same scale — BM25 scores are unbounded, cosine similarity is between -1 and 1. RRF only cares about rank, which makes it robust across different retrieval configurations.

---

**Q: What's the difference between BM25 and vector search? Why do you need both?**
> BM25 is a keyword algorithm — it counts how often your query terms appear in a document, weighted by how rare those terms are across the corpus. It's fast and precise for exact terminology but blind to synonyms. Vector search encodes meaning — "fast vehicle" and "high-speed automobile" land close together in embedding space. But it can miss exact terms if the embedding model wasn't trained on that vocabulary. Hybrid search combines both so you get keyword precision and semantic coverage simultaneously.

---

**Q: How does the minimum similarity threshold work?**
> After RRF fusion, I filter out any chunk whose vector cosine similarity to the query is below 0.3. BM25 can return documents that match query terms but are semantically irrelevant — for example, a document mentioning the word "model" in a completely different context. The threshold gives the vector score veto power. BM25-only hits that aren't in the vector results at all pass through anyway — the reranker will score them and they'll fall naturally to the bottom if they're not useful.

---

### RERANKING

**Q: What's the difference between a bi-encoder and a cross-encoder?**
> A bi-encoder encodes the query and each document independently into fixed-size vectors. You can pre-compute document embeddings, which makes retrieval fast — one forward pass for the query, then a dot product per document. But the model never sees how the query and document interact. A cross-encoder takes both the query and document as a single input and runs full attention across them. This lets it model nuanced relevance — whether a specific phrase in the document directly answers the question — but it requires a separate forward pass for every (query, document) pair. I use the bi-encoder for first-stage retrieval over the whole corpus and the cross-encoder to re-score only the top 20-40 candidates, which bounds the latency cost.

---

**Q: Why does reranking improve results if you already used semantic search?**
> The bi-encoder encodes meaning globally — it produces a single vector representing the whole query and a single vector for the whole document. It can't reason about which specific sentence in the document answers which specific part of the query. The cross-encoder reads both in full and can detect, for example, that the document mentions the query terms but only in a negative or irrelevant context. In most evaluation runs, switching from returning the top semantic hit to returning the top cross-encoder hit improved answer quality noticeably, at the cost of about 300ms of latency.

---

**Q: What model did you use for reranking and why?**
> `cross-encoder/ms-marco-MiniLM-L-6-v2`. It's trained on the MS MARCO passage ranking dataset — 530,000 query-passage pairs from real Bing search sessions with click-through labels. That training distribution is close to what a QA retrieval system sees. The MiniLM variant has 22 million parameters, uses about 300MB of VRAM, and runs in roughly 50-100ms for 20 candidates on a 6GB GPU. That keeps the end-to-end latency under 2 seconds for typical queries.

---

### GENERATION

**Q: How did you prevent hallucinations in the generation step?**
> Three ways. First, the system prompt explicitly instructs the model to answer only from the numbered context chunks, not from general knowledge. Second, it instructs the model to respond with a specific phrase — "I cannot find this in the provided documents" — when the answer isn't in the context. That response is tested in the adversarial eval set. Third, the model is instructed to cite which chunk supports each claim, which makes it possible to audit the answer post-hoc by checking whether the cited chunk actually contains the claim. This citation structure also feeds the faithfulness metric in the evaluation framework.

---

**Q: Why Anthropic's API for generation instead of a local model?**
> Hardware constraint — the RTX 4050 has 6GB of VRAM. The embedding model and cross-encoder together use about 400MB. A usable quantized local LLM (like Phi-3 at Q4 quantization) would consume another 3-4GB, leaving only 1-2GB for the rest of the forward pass, and it would still produce lower quality outputs than Claude Haiku. Running generation via API costs about $0.001 per query and eliminates the VRAM pressure entirely. The architecture is model-agnostic — swapping to a local model is a one-line config change.

---

### EVALUATION

**Q: How did you evaluate whether the pipeline was actually working?**
> I built three eval sets. The curated set contains real questions with manually verified answers and the specific chunk IDs that should be retrieved to answer them — this is the ground truth. The synthetic set is generated by asking the language model to read random chunks and write questions only answerable from those chunks — this scales coverage cheaply. The adversarial set contains out-of-scope questions, questions with misleading phrasing, and questions where the correct answer is "I don't know" — this tests the hallucination guard. I measured faithfulness (are answer claims supported by retrieved chunks), context recall (did we retrieve the right documents), retrieval precision (what fraction of retrieved documents were useful), and latency broken down per stage.

---

**Q: What does faithfulness measure and how is it computed?**
> Faithfulness measures whether the answer is grounded in the retrieved context — it catches hallucinations. For each sentence in the answer, I check whether it shares meaningful tokens (4+ characters) with the retrieved chunks. The ratio of grounded sentences to total sentences is the faithfulness score. A production system would use an NLI model to check semantic entailment rather than token overlap, but the heuristic version catches the clear cases — sentences that make claims about topics not mentioned anywhere in the retrieved documents.

---

**Q: What did you learn from running the evaluation?**
> The most consistent finding was that the reranking stage was the bottleneck — not retrieval, not generation. Increasing the candidate pool from 20 to 50 chunks improved context recall but added 150-200ms to the reranking step. I also found that context recall drops sharply for adversarial queries where the question contains terms that match many irrelevant documents — the minimum similarity threshold helped here. And faithfulness scores were consistently above 0.9, which validated that the citation-style prompt is effective at keeping the model grounded.

---

### DESIGN DECISIONS / TRADE-OFFS

**Q: What would you change if you were building this for production?**
> Several things. I'd replace the heuristic faithfulness metric with an NLI model for more reliable hallucination detection. I'd add metadata filtering — the pipeline supports date and source fields but doesn't yet filter on them at query time. I'd instrument the evaluation runs in an experiment tracking system to compare configuration changes. For scale, I'd move from ChromaDB to a distributed vector store like Qdrant or Weaviate. And I'd add streaming for the generation response to reduce perceived latency.

---

**Q: How does your pipeline handle documents that weren't in the knowledge base?**
> The generation prompt explicitly instructs the model to respond with "I cannot find this in the provided documents" when the answer isn't in the retrieved chunks. The adversarial eval set specifically tests this with out-of-scope queries. The faithfulness score also indirectly detects it — if the model answers despite no relevant chunks being retrieved, the faithfulness score drops because the answer won't share tokens with the context.

---

**Q: Why ChromaDB over FAISS or Pinecone?**
> For a local development pipeline indexing tens of thousands of chunks, ChromaDB is the right trade-off. It has a simple Python API, persistent SQLite storage with no extra server, and supports metadata filtering. FAISS would be faster at query time for large corpora but requires manual index management, no built-in persistence, and separate metadata storage. Pinecone or Qdrant would be the right choice for production scale — the vector store is behind an interface in this codebase, so swapping it out is straightforward.

---

## Important Code Snippets — Explained Simply

---

### 1. RRF Fusion — The Core Algorithm

```python
# From src/retrieval/hybrid_search.py

rrf_scores: dict[str, float] = {cid: 0.0 for cid in candidates}

for rank, (chunk, _) in enumerate(bm25_results, start=1):
    rrf_scores[chunk.id] += 1.0 / (rrf_k + rank)

for rank, (chunk, _) in enumerate(vector_results, start=1):
    rrf_scores[chunk.id] += 1.0 / (rrf_k + rank)
```

**What this does in plain English:**
Each document gets a score. For every retrieval system it appears in, we add `1 / (60 + its rank)`. A document ranked 1st gets `1/61 = 0.016`. Ranked 5th gets `1/65 = 0.015`. A document ranked 1st in both BM25 and vector search gets `0.016 + 0.016 = 0.032` — double any single-system result.

**Why k=60?** It flattens the curve. Without it, rank 1 would be worth `1.0` and rank 2 worth `0.5` — a huge gap. With k=60, rank 1 is `0.016` and rank 2 is `0.016` — nearly equal. This prevents one strong keyword hit from completely dominating a document that was moderately good in both systems.

---

### 2. Token-Aware Chunking with Overlap

```python
# From src/preprocessing/chunker.py

enc = tiktoken.get_encoding("cl100k_base")
tokens = enc.encode(text)

step = chunk_size - overlap  # step = 400 - 50 = 350

while start < len(tokens):
    end = min(start + chunk_size, len(tokens))
    chunk_tokens = tokens[start:end]
    chunk_text = enc.decode(chunk_tokens)
    chunks.append(Chunk(text=chunk_text, metadata=...))
    start += step
```

**What this does in plain English:**
We convert the whole document into a list of tokens (numbers). Then we slide a window of 400 tokens across it, moving forward by 350 each time. The last 50 tokens of each chunk become the first 50 tokens of the next chunk — that's the overlap. We convert each token window back to text to create the chunk.

**Why not just split on sentences?** Sentences don't have predictable token counts. A 20-word sentence might be 22 tokens or 35 tokens depending on word complexity. Token-based splitting gives us exact, consistent prompt budget usage.

---

### 3. Near-Duplicate Removal

```python
# From src/retrieval/hybrid_search.py

accepted_embeddings: list[np.ndarray] = []

for i, (cid, score) in enumerate(ranked):
    emb = all_embeddings[i]
    is_duplicate = False
    for prev_emb in accepted_embeddings:
        if float(np.dot(emb, prev_emb)) >= config.dedup_cosine_threshold:
            is_duplicate = True
            break
    if not is_duplicate:
        accepted.append((candidates[cid], score))
        accepted_embeddings.append(emb)
```

**What this does in plain English:**
We go through the ranked chunks in order. For each new chunk, we compare it to every chunk already accepted. Since embeddings are normalized (unit vectors), `np.dot(a, b)` gives the cosine similarity. If the new chunk is more than 95% similar to one already accepted, we skip it — it's a near-duplicate and would waste prompt space. This is O(n²) but n is at most 40 candidates, so it's fine.

---

### 4. Cross-Encoder Reranking

```python
# From src/reranking/cross_encoder.py

pairs = [(query, chunk.text) for chunk in chunks]
scores: list[float] = self._model.predict(pairs).tolist()
ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
result = [(chunk, float(score)) for chunk, score in ranked[:k]]
```

**What this does in plain English:**
We form pairs of (question, document) for every candidate chunk — if we have 20 candidates, we form 20 pairs. We feed all 20 pairs to the cross-encoder in one batched call. It returns one relevance score per pair. We sort by score descending and take the top k. The model does this in one `predict()` call because it's batched — internally it runs 20 forward passes, one per pair.

**Why do the scores look like 5.2 or -3.1?** The cross-encoder outputs raw logits (unbounded numbers) — not probabilities. Higher is more relevant, but 5.0 doesn't mean "50% relevant." We only care about the relative ordering.

---

### 5. Config as a Singleton

```python
# From src/config.py

class Config(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    chunk_size: int = 400
    device: str = Field(default="auto")

    @field_validator("device", mode="after")
    @classmethod
    def resolve_device(cls, v: str) -> str:
        if v == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return v

config = Config()  # module-level singleton
```

**What this does in plain English:**
`Config` is a Pydantic class that reads values from `.env` file and environment variables, validates them, and applies defaults. The `device` field uses a validator — a function that runs automatically when the object is created — to check if a GPU is available and set the device accordingly. The last line creates one instance at module load time. Every other file imports this same instance: `from src.config import config`. This means there's one source of truth for all settings, and they can all be overridden from the environment without changing code.

---

### 6. Citation Prompt and Hallucination Guard

```python
# From src/generation/generator.py

_SYSTEM_PROMPT = """\
You are a precise, grounded assistant. Follow these rules without exception:

1. Answer using ONLY the information in the numbered context chunks below.
2. After each factual claim, cite the chunk number in square brackets, e.g. [1] or [2].
3. If the answer cannot be found in the provided context, respond with exactly:
   "I cannot find this in the provided documents."
4. Do not speculate, infer beyond the context, or draw on external knowledge.
"""
```

**What this does in plain English:**
This is the system prompt — the standing instruction the model receives before every query. Rule 1 restricts the model to the provided context. Rule 2 forces inline citations so we can trace every claim back to a source. Rule 3 gives the model an explicit escape hatch — a specific phrase to say when it doesn't know — instead of letting it make something up. Rule 4 closes the loophole of "technically correct but from training data." The adversarial eval set tests that Rule 3 fires correctly on out-of-scope queries.

---

## Common Follow-Up Questions About Code

**Q: Why `enumerate(bm25_results, start=1)` instead of `start=0`?**
> RRF uses rank in the denominator. If we started at 0, the top document would get `1 / (60 + 0) = 1/60`, but so would every other document at rank 0 — except only one document is rank 0. The convention is 1-based ranking, so rank 1 gets `1/61`. This is standard in all published RRF implementations.

---

**Q: Why `normalize_embeddings=True` in the embedder?**
> L2-normalizing vectors means every vector has length 1. When all vectors are unit length, the dot product between two vectors equals their cosine similarity. This lets ChromaDB compute similarity with a simple dot product instead of the full cosine formula, and it means we can compare BM25 scores and embedding scores in the context of RRF without worrying about scale differences.

---

**Q: Why mock `VectorStore`, `Embedder`, and `Generator` in tests instead of using them directly?**
> The real embedder loads a 90MB model from HuggingFace and requires PyTorch. The real VectorStore writes to disk. The real generator makes an API call that costs money and requires a key. Mocking them means tests run instantly, without a GPU, without network access, and without credentials — in any CI environment. The tests verify the pipeline's logic (RRF scores, chunk ordering, latency tracking) independently of whether the ML models themselves are working correctly.

---

**Q: What does `bm25s.tokenize(query, stopwords="en")` do?**
> It splits the query into tokens (words), converts to lowercase, and removes common English stop words like "the", "is", "in", "a". Stop words have high frequency and low information value — including them would dilute BM25 scores. The resulting list of meaningful tokens is what BM25 uses to search the index.
