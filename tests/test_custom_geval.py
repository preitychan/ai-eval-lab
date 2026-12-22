import os

from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams

THRESHOLD = 0.6


def test_correctness_and_conciseness(golden, make_test_case):
    metric = GEval(
        name="Correctness & Conciseness",
        criteria=(
            "Determine whether the actual output is factually consistent with the "
            "expected output and answers directly without unnecessary padding."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.EXPECTED_OUTPUT,
        ],
        threshold=THRESHOLD,
        model=os.getenv("JUDGE_MODEL", "gpt-4o-mini"),
    )
    assert_test(make_test_case(golden), [metric])
