import os

from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval import assert_test
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCaseParams



def test_answer_relevancy(golden, make_test_case):
    metric = AnswerRelevancyMetric(
        threshold=0.7, model=os.getenv("JUDGE_MODEL", "gpt-4o-mini")
    )
    assert_test(make_test_case(golden), [metric])

def test_faithfulness(golden, make_test_case):
    metric = FaithfulnessMetric(
        threshold=0.8, model=os.getenv("JUDGE_MODEL", "gpt-4o-mini")
    )
    assert_test(make_test_case(golden), [metric])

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
        threshold=0.6,
        model=os.getenv("JUDGE_MODEL", "gpt-4o-mini"),
    )
    assert_test(make_test_case(golden), [metric])