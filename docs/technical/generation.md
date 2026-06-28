# Grounded Generation

## Prompt Design

The generation prompt has two components:

**System message** (static, sent with every request):
```
You are a precise, grounded assistant. Follow these rules without exception:

1. Answer using ONLY the information in the numbered context chunks below.
2. After each factual claim, cite the chunk number in square brackets, e.g. [1] or [2].
3. If the answer cannot be found in the provided context, respond with exactly:
   "I cannot find this in the provided documents."
4. Do not speculate, infer beyond the context, or draw on external knowledge.
```

**User message** (dynamic, constructed per query):
```
Context:
[1] {chunk_1_text}
    (Source: {source}, Section: {section_title})
[2] {chunk_2_text}
    ...

Question: {query}
```

## Citation Format

Each context chunk is numbered starting from [1]. The model is instructed to append `[N]` after each factual claim. The `Generator` class parses these inline citations with a regex and maps them back to the original `chunk.id`, enabling:
- Tracing exactly which chunk supported which claim
- Evaluating faithfulness (are cited chunks actually relevant?)
- Presenting sources to end users

## Hallucination Guard

The "I cannot find this in the provided documents." response is explicitly instructed and deterministic. The adversarial eval set tests that queries without corresponding context trigger this response rather than a confabulated answer.

## Model: `claude-haiku-4-5`

Chosen for:
- Low latency (sub-second for typical RAG responses)
- Low cost (appropriate for development evaluation loops)
- Strong instruction following (reliably follows the citation and grounding rules)

The `ANTHROPIC_MODEL` config key can be changed to `claude-sonnet-4-6` for higher quality at higher cost/latency.

## Token Budget

- `max_tokens = 1024` — sufficient for most factual RAG responses
- Input token count = system prompt + context chunks + question
- With 5 chunks of 400 tokens each, input is roughly 2100-2500 tokens

Tracking `input_tokens` and `output_tokens` in `QueryResult` enables cost monitoring.
