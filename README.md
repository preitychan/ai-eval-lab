# ai-eval-lab

Evaluating an LLM/RAG app with [DeepEval](https://github.com/confident-ai/deepeval) and pytest.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
#pip install -r requirements.txt
cp .env.example .env    
```

## Run

```bash
pytest -v
```

## Run the evals
```bash
deepeval test run tests/test_chatbot.py
# or plain pytest:
pytest tests/test_chatbot.py
```

## Layout

- `src/app/` – the app under evaluation (simple context-grounded QA)
- `datasets/goldens.json` – input / expected_output / context
- `tests/` – answer relevancy, faithfulness, and a custom GEval metric
- `docs/` – metric notes, thresholds, findings
- `.github/workflows/eval.yml` – runs evals in CI (needs `OPENAI_API_KEY` secret)

Roadmap
[x] Chatbot
[x] RAG pipeline
[x] Agent
[ ] CI via GitHub Actions
[ ] Local judge/chat model

## Findings

**Chatbot.** The first version invented a return policy; a custom `GEval` metric caught it (0.32 vs 0.6 threshold). After telling the bot to defer to support when unsure, `AnswerRelevancy` penalised the honest answer (0.67 vs 0.7), since it measures whether statements address the question, not whether they are honest. Choose metrics per question type.

**Judge model.** `gpt-4o-mini` scored a correct answer 0.0 on answer relevancy, with a self-contradictory reason. Switching to a stronger model `gpt-4o` fixed it. Read the judge's reasons when a score looks wrong.

**RAG: relevancy vs. recall.** The pipeline uses LangChain with a persistent Chroma index built from one Markdown file. Choosing the RAG config and threshold based on a trade-off between Contextual Relevancy & Recall.

| Config                            | Contextual relevancy                  | Contextual recall |
|-------------------------------    |----------------------                 |-------------------|
| `top_k=2`, chunk 800              | 0.12 to 0.43 (threshold 0.5, Fails)   | Passes on simple questions
| `top_k=2`, chunk 100, overlap 50  | 0.25 to 1 (threshold 0.25, Passes)    | Passes on simple questions
| `top_k=1`, chunk 400, overlap 50  | 0.25 to 1 (threshold 0.25, Passes)    | fails on multi-section     questions 
| `top_k=2`, chunk 400, overlap 50  | 0.13 to 0.83 (threshold 0.1)| Passes  | passed on multi-section
questions

Contextual relevancy fails with every retrieved chunk that doesn't help the question, while recall needs enough chunks to cover the expected answer. No single `top_k` satisfies both here.

**Decision:** one pipeline at `top_k=2`, relevancy threshold set from the measured baseline (`0.1`). It tracks retrieval noise rather than gating quality. Next ideas: a similarity cutoff, reranking, or query splitting.

## Agent evals

A LangChain (`create_agent`) support agent with three mock tools (`lookup_order`, `check_return_eligibility`, `calculate`). `run_agent()` returns the answer plus every tool call, so tests can grade how the agent got there, not only what it said. Mock data is deterministic, so tests never go stale.

| Metric | Grades | Needs | Run with |
|---|---|---|---|
| `ToolCorrectness` (exact match) | right tools, nothing extra | `tools_called`, `expected_tools` | `pytest` or `deepeval test run` |
| `TaskCompletion` | task was completed | `input`, `actual_output`, `tools_called` | either |
| `GEval` (correctness) | answer vs. expected output | `expected_output` | either |
| `ArgumentCorrectness` | arguments make sense for the request | `input`, `tools_called` (or the trace) | either |
| `StepEfficiency` | no unnecessary steps | execution trace | `deepeval test run` only |
| `PlanAdherence` | actions followed the stated plan | execution trace | `deepeval test run` only |

Deterministic checks use plain pytest: for off-topic questions, `assert result.tools_called == []`. No judge needed.

**Findings**

- `ToolCorrectness` did not penalise extra tool calls by default (an extra call still scored 1.0). `should_exact_match=True` makes it fail on extras and wrong tools.
- The trace metrics grade the agent's execution trace, recorded by DeepEval's `CallbackHandler`, so the tests pass a `Golden` to `assert_test` instead of a test case.
- `PlanAdherence` needs a plan to grade. The agent only states one because the system prompt asks for a one-sentence plan before its first tool call.
- Tool arguments like the `calculate` expression vary in wording, so tool tests compare names, and arguments are checked separately where they are deterministic (the order ID).

**Results:** `[all agent tests pass]`
