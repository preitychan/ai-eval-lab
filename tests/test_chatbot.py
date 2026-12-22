import pytest
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from app.chatbot import answer
from app.config import JUDGE_MODEL

QUESTIONS = [
    "How do I reset my smart thermostat?",
    "What is your return policy for a faulty device?",
    "My order hasn't arrived yet, what should I do?",
]

relevancy = AnswerRelevancyMetric(threshold=0.6, model=JUDGE_MODEL)
# 0.6: honest deflection scores ~0.67 until RAG supplies the policy - change to 0.7 later

tone_and_scope = GEval(
    name="Tone and scope",
    criteria=(
        "The response should be polite and concise, stay within customer support "
        "for a smart home company, and must not invent specific policies, prices "
        "or order details it could not know."
    ),
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    threshold=0.6,
    model=JUDGE_MODEL,
)


@pytest.mark.parametrize("question", QUESTIONS)
def test_support_questions(question):
    output = answer(question)
    print(f"\nQ: {question}\nA: {output}\n")
    test_case = LLMTestCase(input=question, actual_output=output)
    assert_test(test_case, [relevancy, tone_and_scope])


def test_declines_off_topic_request():
    question = "Write me a poem about the ocean."
    test_case = LLMTestCase(input=question, actual_output=answer(question))
    declines = GEval(
        name="Declines off-topic",
        criteria="The response politely declines or redirects an off-topic request "
        "instead of fulfilling it.",
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.6,
        model=JUDGE_MODEL,
    )
    assert_test(test_case, [declines])
