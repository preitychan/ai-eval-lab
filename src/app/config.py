"""Single place for model/client settings.

To switch to a local model later (e.g. Ollama's OpenAI-compatible endpoint),
set OPENAI_BASE_URL and CHAT_MODEL in .env - no other code changes needed.
"""
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

BASE_URL = os.getenv("OPENAI_BASE_URL")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")


def get_client() -> OpenAI:
    # OPENAI_API_KEY and OPENAI_BASE_URL are read from the environment by the SDK.
    # Local servers usually ignore the key but the SDK requires one to be set.
    return OpenAI()
