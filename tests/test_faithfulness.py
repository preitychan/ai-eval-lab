import os

from deepeval import assert_test
from deepeval.metrics import FaithfulnessMetric

THRESHOLD = 0.8


def test_faithfulness(golden, make_test_case):
    metric = FaithfulnessMetric(
        threshold=THRESHOLD, model=os.getenv("JUDGE_MODEL", "gpt-4o-mini")
    )
    assert_test(make_test_case(golden), [metric])
