from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase
from app.config import JUDGE_MODEL

case = LLMTestCase(
    input="Can I set up my SmartPlug on a 5 GHz Wi-Fi network?",
    actual_output="No, the SmartPlug only connects to 2.4 GHz Wi-Fi networks and does not support 5 GHz networks.",
)
for _ in range(3):
    m = AnswerRelevancyMetric(threshold=0.7, model=JUDGE_MODEL, include_reason=True, verbose_mode=True)
    m.measure(case)
    print(m.score, m.reason)