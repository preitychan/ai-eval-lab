"""A small customer-support chatbot for a fictional company."""
from app.config import CHAT_MODEL, get_client

SYSTEM_PROMPT = """You are a friendly support assistant for Acme Gadgets, a company
that sells smart home devices. Be concise and polite. Only answer questions about
Acme Gadgets, its products, orders and returns.

You do not have access to Acme's policies, prices, or order data. For questions about
return terms, refund windows, or order status, do not state specifics: briefly say you
don't have those details and direct the customer to the Acme support team.
Politely decline unrelated requests."""


def answer(question: str, history: list[dict] | None = None) -> str:
    """Return the chatbot's reply to `question`.

    `history` is an optional list of {"role": ..., "content": ...} messages.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += history or []
    messages.append({"role": "user", "content": question})

    response = get_client().chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=0,
    )
    return response.choices[0].message.content
