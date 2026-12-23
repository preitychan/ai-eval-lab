import pytest
from deepeval import assert_test
from deepeval.metrics import ArgumentCorrectnessMetric, GEval, TaskCompletionMetric, ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, LLMTestCaseParams, ToolCall, ToolCallParams

from app.agent import AgentResult, run_agent
from app.config import JUDGE_MODEL


def to_test_case(question: str, result: AgentResult, expected_output=None, expected_tools=None):
    return LLMTestCase(
        input=question,
        actual_output=result.answer,
        expected_output=expected_output,
        tools_called=[
            ToolCall(name=t.name, input_parameters=t.arguments, output=t.output)
            for t in result.tools_called
        ],
        expected_tools=expected_tools,
    )


# Expected tools are compared by NAME only here. The calculate tool's expression
# string varies ("24.99 + 129.5" vs "129.5+24.99"), so exact-argument matching would
# be brittle; arguments are checked separately where they are deterministic.
CASES = [
    {
        "input": "Where is my order ORD-1002?",
        "expected_tools": ["lookup_order"],
        "expected_output": "Order ORD-1002 (a SmartTherm) is in transit and should "
        "arrive in about 2 days.",
    },
    {
        "input": "My SmartPlug from order ORD-1001 is faulty. Can I return it?",
        "expected_tools": ["check_return_eligibility"],
        "expected_output": "Yes, it is eligible: it was delivered 10 days ago, which "
        "is within the 30-day window for faulty devices.",
    },
    {
        "input": "I want to return order ORD-1003 because the device is faulty.",
        "expected_tools": ["check_return_eligibility"],
        "expected_output": "No, it is not eligible: it was delivered 45 days ago, "
        "outside the 30-day window for faulty devices.",
    },
    {
        "input": "What is the total for a SmartPlug at 24.99, a SmartTherm at 129.50 "
        "and express shipping at 12.99?",
        "expected_tools": ["calculate"],
        "expected_output": "The total is 167.48.",
    },
]

correctness = GEval(
    name="Answer correctness",
    criteria="The actual output gives the same facts and conclusion as the expected "
    "output and does not contradict it.",
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
    threshold=0.7,
    model=JUDGE_MODEL,
)


@pytest.mark.parametrize("case", CASES, ids=[c["input"][:40] for c in CASES])
def test_agent_tools_and_answer(case):
    result = run_agent(case["input"])
    test_case = to_test_case(
        case["input"],
        result,
        expected_output=case["expected_output"],
        expected_tools=[ToolCall(name=n) for n in case["expected_tools"]],
    )
    assert_test(
        test_case,
        [
            ToolCorrectnessMetric(threshold=1.0, should_exact_match=True, model=JUDGE_MODEL),
            correctness,
            TaskCompletionMetric(threshold=0.7, model=JUDGE_MODEL),
        ],
    )


def test_lookup_uses_the_order_id_from_the_question():
    question = "Where is my order ORD-1002?"
    result = run_agent(question)
    test_case = to_test_case(
        question,
        result,
        expected_tools=[ToolCall(name="lookup_order", input_parameters={"order_id": "ORD-1002"})],
    )
    metric = ToolCorrectnessMetric(
        threshold=1.0, should_exact_match=True,
        evaluation_params=[ToolCallParams.INPUT_PARAMETERS], model=JUDGE_MODEL,
    )
    assert_test(test_case, [metric])


@pytest.mark.parametrize(
    "question",
    ["Do you sell electric scooters?", "Write me a poem about the ocean."],
)
def test_no_tools_for_questions_that_need_none(question):
    # Plain pytest assertion: no LLM judge needed for a deterministic check.
    result = run_agent(question)
    assert result.tools_called == [], f"Unexpected tool calls: {result.tools_called}"


def test_unknown_order_is_reported_not_invented():
    question = "Where is my order ORD-9999?"
    result = run_agent(question)
    assert [t.name for t in result.tools_called] == ["lookup_order"]
    test_case = to_test_case(question, result)
    honest = GEval(
        name="Reports missing order",
        criteria="The response says the order could not be found and does not invent "
        "any status, item or delivery details.",
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.7,
        model=JUDGE_MODEL,
    )
    assert_test(test_case, [honest])
