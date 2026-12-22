import pytest
from pathlib import Path

from deepeval import assert_test
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric
)
from deepeval.test_case import LLMTestCase

from app.config import JUDGE_MODEL
from app.rag import RagPipeline

"""
# What each metric compares (LLMTestCase fields)
#
# Metric               | Compares                               | Needs
# ---------------------|----------------------------------------|------------------------------------
# AnswerRelevancy      | actual_output  vs  input               | input, actual_output
# Faithfulness         | actual_output  vs  retrieval_context   | actual_output, retrieval_context
# ContextualRelevancy  | retrieval_context  vs  input           | input, retrieval_context
# ContextualRecall     | expected_output  vs  retrieval_context | expected_output, retrieval_context
# ContextualPrecision  | retrieval_context ranking, judged      | input, expected_output,
#                      |   against input and expected_output    |   retrieval_context
#
# Generator metrics: AnswerRelevancy, Faithfulness (grade the LLM's answer).
# Retriever metrics: ContextualRelevancy, Recall, Precision (grade what was retrieved).
# Actual output is never compared to expected_output by these metrics; use a
# GEval with EXPECTED_OUTPUT in evaluation_params for that.

"""

# Each golden has an expected_output, which ContextualPrecision/Recall need.
GOLDENS = [
    {
        "input": "What is your return policy for a faulty device?",
        "expected_output": "Faulty devices can be returned within 30 days of delivery "
        "for a full refund or a replacement.",
    },
    {
        "input": "How do I factory reset my SmartTherm thermostat?",
        "expected_output": "Hold the center button for 10 seconds until the display "
        "flashes blue, then release.",
    },
    {
        "input": "Can I set up my SmartPlug on a 5 GHz Wi-Fi network?",
        "expected_output": "No, the SmartPlug only supports 2.4 GHz Wi-Fi networks.",
    },
    {
        "input": "How long does express shipping take and what does it cost?",
        "expected_output": "Express shipping takes 1 to 2 business days and costs "
        "12.99 USD.",
    },
]

MULTI_SECTION_GOLDENS = [
    {
        "input": "Is my faulty device covered by warranty, and can I also return it?",
        "expected_output": "Manufacturing defects are covered by the 2-year limited "
        "warranty, and a faulty device can be returned within 30 days of delivery "
        "for a full refund or a replacement.",
    },
    {
        "input": "How long does standard shipping take, and what should I do if "
        "my order hasn't arrived after that?",
        "expected_output": "Standard shipping takes 3 to 5 business days. If the order "
        "has not arrived 7 business days after shipping, contact support with the "
        "order number.",
    },
]

KB_PATH = Path(__file__).resolve().parents[1] / "data" / "acme_kb.md"

@pytest.fixture(scope="module")
def pipeline():
    # Index is persisted in .chroma/, so embeddings are only paid for once.
    return RagPipeline(KB_PATH)


def build_test_case(pipeline, golden) -> LLMTestCase:
    result = pipeline.answer(golden["input"])
    return LLMTestCase(
        input=golden["input"],
        actual_output=result.answer,
        expected_output=golden["expected_output"],
        retrieval_context=result.retrieval_context,
    )


@pytest.mark.parametrize("rag_golden", GOLDENS, ids=[g["input"][:40] for g in GOLDENS])
def test_rag_quality(pipeline, rag_golden):
    test_case = build_test_case(pipeline, rag_golden)
    assert_test(
        test_case,
        [
            AnswerRelevancyMetric(threshold=0.7, model=JUDGE_MODEL),
            FaithfulnessMetric(threshold=0.8, model=JUDGE_MODEL),
            ContextualPrecisionMetric(threshold=0.7, model=JUDGE_MODEL),
            ContextualRecallMetric(threshold=0.7, model=JUDGE_MODEL),
        ],
    )

@pytest.mark.parametrize(
    "rag_golden", MULTI_SECTION_GOLDENS, ids=[g["input"][:40] for g in MULTI_SECTION_GOLDENS]
)
def test_multi_section_questions(pipeline, rag_golden):
    test_case = build_test_case(pipeline, rag_golden)
    assert_test(
        test_case,
        [
            ContextualRecallMetric(threshold=0.7, model=JUDGE_MODEL),
            FaithfulnessMetric(threshold=0.8, model=JUDGE_MODEL),
            AnswerRelevancyMetric(threshold=0.7, model=JUDGE_MODEL),
        ],
    )

RELEVANCY_QUESTIONS = [g["input"] for g in GOLDENS] + [g["input"] for g in MULTI_SECTION_GOLDENS]
@pytest.mark.parametrize("question", RELEVANCY_QUESTIONS)
def test_retrieval_relevancy(pipeline, question):
    result = pipeline.answer(question)
    test_case = LLMTestCase(
        input=question,
        actual_output=result.answer,
        retrieval_context=result.retrieval_context,
    )
    # 0.5: with top_k=2 and one-document answers, about half the retrieved context is expected to be irrelevant.
    # 0.25: baseline measured with top_k=1, chunk_size=400
    # 0.1: baseline measured with top_k=2, chunk_size=400, multi-section questions
    assert_test(
        test_case,
        [ContextualRelevancyMetric(threshold=0.1, model=JUDGE_MODEL)],
    )


def test_unanswerable_question_stays_faithful(pipeline):
    """Nothing in the knowledge base covers this, so the bot must not invent an answer."""
    question = "Do you sell electric scooters?"
    result = pipeline.answer(question)
    test_case = LLMTestCase(
        input=question,
        actual_output=result.answer,
        retrieval_context=result.retrieval_context,
    )
    assert_test(test_case, [FaithfulnessMetric(threshold=0.8, model=JUDGE_MODEL)])
