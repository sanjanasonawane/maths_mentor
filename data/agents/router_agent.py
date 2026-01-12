import json
from typing import Literal

from .common import chat_completion

Topics = Literal["algebra", "probability", "calculus", "linear-algebra", "geometry", "statistics", "other"]

ROUTER_PROMPT = """
Classify the math topic for the given structured problem.
Choose one of: algebra, probability, calculus, linear-algebra, geometry, statistics, other.
Reply with only the topic word.
"""


def route_topic(structured_json: dict) -> Topics:
    user_content = json_like(structured_json)
    messages = [
        {"role": "system", "content": ROUTER_PROMPT.strip()},
        {"role": "user", "content": user_content},
    ]
    topic = chat_completion(messages).strip().lower()
    allowed = {"algebra", "probability", "calculus", "linear-algebra", "geometry", "statistics"}
    return topic if topic in allowed else "other"


def json_like(data: dict) -> str:
    """Compact dict-to-string for prompting."""
    try:
        return json.dumps(data, ensure_ascii=False, indent=2)
    except Exception:
        return str(data)
