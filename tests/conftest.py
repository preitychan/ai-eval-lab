import json
from pathlib import Path

import pytest
from dotenv import load_dotenv

from app import answer

load_dotenv()

GOLDENS_PATH = Path(__file__).parent.parent / "datasets" / "goldens.json"


def load_goldens() -> list[dict]:
    return json.loads(GOLDENS_PATH.read_text())


@pytest.fixture(scope="session")
def goldens() -> list[dict]:
    return load_goldens()


def pytest_generate_tests(metafunc):
    if "golden" in metafunc.fixturenames:
        goldens = load_goldens()
        metafunc.parametrize("golden", goldens, ids=[g["input"][:40] for g in goldens])


@pytest.fixture
def make_test_case():
    from deepeval.test_case import LLMTestCase

    def _make(golden: dict) -> LLMTestCase:
        return LLMTestCase(
            input=golden["input"],
            actual_output=answer(golden["input"], golden["context"]),
            expected_output=golden["expected_output"],
            retrieval_context=golden["context"],
            context=golden["context"],
        )

    return _make
