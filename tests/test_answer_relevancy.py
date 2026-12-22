import os

from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric

THRESHOLD = 0.7


def test_answer_relevancy(golden, make_test_case):
    metric = AnswerRelevancyMetric(
        threshold=THRESHOLD, model=os.getenv("JUDGE_MODEL", "gpt-4o-mini")
    )
    assert_test(make_test_case(golden), [metric])
