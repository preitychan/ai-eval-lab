# Metrics, thresholds and findings

| Metric | Test | Threshold | Notes |
| --- | --- | --- | --- |
| Answer Relevancy | `tests/test_answer_relevancy.py` | 0.7 | Is the answer on-topic for the question? |
| Faithfulness | `tests/test_faithfulness.py` | 0.8 | Is the answer grounded in the retrieved context? |
| GEval (custom) | `tests/test_custom_geval.py` | 0.6 | Correctness and conciseness vs. expected output |

## Findings

_Record run results, threshold changes and failure analysis here._
