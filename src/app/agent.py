"""A small tool-calling support agent for the fictional Acme Gadgets (LangChain).

Built with LangChain's `create_agent` (LangChain v1+). `run_agent()` keeps the same
interface as the plain-SDK version: it returns the answer plus every tool call, so
the DeepEval tests can grade how the agent reached its answer.
"""
import ast
import json
import operator
from dataclasses import dataclass, field
from typing import Literal

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError

from app.config import BASE_URL, CHAT_MODEL

# --- Mock data (deterministic: no real dates, so tests never go stale) -----------
ORDERS = {
    "ORD-1001": {"item": "SmartPlug", "status": "delivered", "days_since_delivery": 10},
    "ORD-1002": {"item": "SmartTherm", "status": "in_transit", "estimated_delivery_days": 2},
    "ORD-1003": {"item": "SmartPlug", "status": "delivered", "days_since_delivery": 45},
}
FAULTY_RETURN_DAYS = 30  # matches the knowledge base used in the RAG stage
OTHER_RETURN_DAYS = 14

SYSTEM_PROMPT = """You are a support agent for Acme Gadgets. Use the provided tools to
look up facts instead of guessing, and use the fewest tool calls needed. Do not call a
tool when you can answer without one. Only help with Acme orders, returns and simple
price calculations; politely decline anything else. Be concise.

Before your first tool call, state your plan in one sentence: which tool(s) you will
use and why. Do not add a plan when you answer without tools."""


# --- Tools (the docstring is the description the model sees) -----------------------
@tool
def lookup_order(order_id: str) -> dict:
    """Get the status and details of an order, e.g. where it is. order_id looks like ORD-1001."""
    order = ORDERS.get(order_id)
    return {"order_id": order_id, **order} if order else {"error": f"Order {order_id} not found"}


@tool
def check_return_eligibility(order_id: str, reason: Literal["faulty", "other"]) -> dict:
    """Check whether an order can be returned. Looks up the order itself."""
    order = ORDERS.get(order_id)
    if not order:
        return {"error": f"Order {order_id} not found"}
    if order["status"] != "delivered":
        return {"order_id": order_id, "eligible": False, "explanation": "Order not delivered yet"}
    window = FAULTY_RETURN_DAYS if reason == "faulty" else OTHER_RETURN_DAYS
    days = order["days_since_delivery"]
    return {
        "order_id": order_id,
        "eligible": days <= window,
        "days_since_delivery": days,
        "return_window_days": window,
    }


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.USub: operator.neg,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Unsupported expression")


@tool
def calculate(expression: str) -> dict:
    """Evaluate an arithmetic expression using + - * / and parentheses."""
    try:
        return {"expression": expression, "result": round(_eval(ast.parse(expression, mode="eval").body), 2)}
    except Exception as exc:  # bad input is returned to the model, not raised
        return {"error": str(exc)}


TOOLS = [lookup_order, check_return_eligibility, calculate]


# --- Agent -------------------------------------------------------------------------
@dataclass
class ToolRecord:
    name: str
    arguments: dict
    output: dict


@dataclass
class AgentResult:
    answer: str
    tools_called: list[ToolRecord] = field(default_factory=list)


def default_llm() -> ChatOpenAI:
    kwargs = {"model": CHAT_MODEL, "temperature": 0}
    if BASE_URL:
        kwargs["base_url"] = BASE_URL
    return ChatOpenAI(**kwargs)


def build_agent(llm=None):
    return create_agent(model=llm or default_llm(), tools=TOOLS, system_prompt=SYSTEM_PROMPT)


def _parse(content):
    try:
        return json.loads(content)
    except (TypeError, ValueError):
        return {"raw": content}


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict))


def run_agent(
    question: str, max_steps: int = 5, agent=None, callbacks=None
) -> AgentResult:
    agent = agent or build_agent()
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config={"recursion_limit": 2 * max_steps + 1, "callbacks": callbacks or []},
        )
    except GraphRecursionError:
        return AgentResult(answer="Sorry, I could not complete that request.")

    messages = result["messages"]
    outputs = {m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)}
    called = [
        ToolRecord(tc["name"], tc["args"], _parse(outputs.get(tc["id"])))
        for m in messages
        if isinstance(m, AIMessage)
        for tc in m.tool_calls
    ]
    return AgentResult(answer=_text(messages[-1].content), tools_called=called)
