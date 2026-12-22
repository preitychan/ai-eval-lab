"""Minimal RAG-style app under evaluation: answers a question using supplied context."""
import os

from openai import OpenAI

SYSTEM_PROMPT = (
    "Answer the question using only the provided context. "
    "If the context is insufficient, say you don't know."
)


def answer(question: str, context: list[str]) -> str:
    client = OpenAI()
    response = client.chat.completions.create(
        model=os.getenv("APP_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "Context:\n" + "\n".join(context) + f"\n\nQuestion: {question}",
            },
        ],
    )
    return response.choices[0].message.content or ""
