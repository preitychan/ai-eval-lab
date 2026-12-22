## Findings

What I learned building and evaluating the chatbot and RAG pipeline with DeepEval.

### 1. Chatbot: the eval caught a hallucinated policy

The first version of the support chatbot answered "What is your return policy for a
faulty device?" with specific terms (30 days, original packaging, accessories) that
appeared nowhere in its prompt. The custom `GEval` "Tone and scope" metric flagged it
(score 0.32, threshold 0.6).

I fixed it by telling the bot to say when it lacks details and direct customers to
support. That produced a new failure: `AnswerRelevancyMetric` scored the honest
deflection at 0.67 (threshold 0.7). The metric measures whether statements address the
question, not whether the answer is honest, so a correct "I don't know" is penalised.
I lowered the threshold for that test and noted why. The proper fix was to give the bot
real information, which is what the RAG stage does.

**Takeaway:** relevancy and honesty can pull in opposite directions. Choose metrics per
question type rather than applying the same set everywhere.

### 2. The judge model matters

With `gpt-4o-mini` as the judge, a correct answer ("No, the SmartPlug only supports
2.4 GHz networks") received an answer-relevancy score of 0.0, with a reason that
contradicted itself. Switching the judge to `[stronger model]` fixed it, while the other
metrics had already passed. Using a judge at least as capable as the system under test,
and spot-checking the judge's reasons, is part of trusting the numbers.

### 3. RAG: relevancy vs. recall is a real trade-off

The pipeline uses LangChain with a persistent Chroma index built from a single Markdown
file (split on headers, then size-capped). Retrieval settings affect the metrics
differently:

| Configuration | Contextual relevancy | Contextual recall | Notes |
|---|---|---|---|
| `top_k=2`, `chunk_size=800` | 0.12 to 0.43 (failing at 0.5) | `[pass/fail]` | Whole sections retrieved; most of the context is unrelated to any one question |
| `top_k=2`, `chunk_size=100`, `overlap=50` | `[scores]` | `[pass/fail]` | Passed, but chunks are about one sentence and overlap heavily |
| `top_k=1`, `chunk_size=400`, `overlap=50` | (threshold 0.25) | `[pass/fail]` | Good for single-section questions; recall is at risk for questions that span sections |
| `top_k=2`, `chunk_size=400`, `overlap=50` | 0.13 and 0.17 on failing cases | passes on multi-section questions | Fixes recall, brings relevancy noise back |

**Why:** `ContextualRelevancyMetric` scores the share of retrieved statements that are
relevant to the question, so every extra chunk that does not help lowers the score.
`ContextualRecallMetric` checks that the retrieved context contains what the expected
answer needs, so questions spanning two sections need more than one chunk. No single
`top_k` satisfies both on this knowledge base.

**Decision:** keep one pipeline with `top_k=2`, and set the contextual relevancy
threshold from the measured baseline (`[0.1]`). That threshold tracks retrieval noise
and is not a quality gate, so it will only catch large regressions.

**Possible next steps:** a similarity-score cutoff so a second chunk is included only
when it is relevant, reranking, or splitting compound questions into sub-queries.

### 4. Metric notes

- `AnswerRelevancy` and `Faithfulness` need only the actual output (plus context for
  faithfulness). `ContextualPrecision` and `ContextualRecall` also need an
  `expected_output`, because grading a retriever requires knowing what it should have
  found.
- With `top_k=1`, contextual precision has nothing to rank, so a pass says little.
- LLM-judged scores vary between runs and models. Treat a single run as a sample, and
  read the judge's reasons when a score looks wrong.
