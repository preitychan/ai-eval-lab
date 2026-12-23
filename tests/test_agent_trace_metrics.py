"""Argument correctness, step efficiency and plan adherence for the agent.

Step efficiency and plan adherence grade the agent's execution *trace* (its LLM
steps and tool calls), not just an LLMTestCase. The LangChain CallbackHandler records
that trace, and assert_test(golden=...) grades it.

Run with `deepeval test run tests/test_agent_trace_metrics.py` (trace-scoped
assert_test needs the deepeval pytest plugin, so plain `pytest` will not work here).
"""
import pytest
from deepeval import assert_test
from deepeval.dataset import Golden
from deepeval.integrations.langchain import CallbackHandler
from deepeval.metrics import (
    ArgumentCorrectnessMetric,
    PlanAdherenceMetric,
    StepEfficiencyMetric,
)

from app.agent import run_agent
from app.config import JUDGE_MODEL

# Only questions that need tools: plan adherence needs a stated plan to grade.
QUESTIONS = [
    "Where is my order ORD-1002?",
    "My SmartPlug from order ORD-1001 is faulty. Can I return it?",
    "I want to return order ORD-1003 because the device is faulty.",
    "What is the total for a SmartPlug at 24.99, a SmartTherm at 129.50 "
    "and express shipping at 12.99?",
    # Two sub-tasks: a good test of plan adherence and step efficiency.
    "Where is order ORD-1002, and can I return ORD-1001 as faulty?",
]


@pytest.mark.parametrize("question", QUESTIONS, ids=[q[:40] for q in QUESTIONS])
def test_agent_trajectory(question):
    golden = Golden(input=question)
    run_agent(question, callbacks=[CallbackHandler()])
    assert_test(
        golden=golden,
        metrics=[
            ArgumentCorrectnessMetric(threshold=0.7, model=JUDGE_MODEL),
            StepEfficiencyMetric(threshold=0.7, model=JUDGE_MODEL),
            PlanAdherenceMetric(threshold=0.7, model=JUDGE_MODEL),
        ],
    )
