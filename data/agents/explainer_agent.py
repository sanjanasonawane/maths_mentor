import json
from typing import Dict

from .common import chat_completion

EXPLAINER_PROMPT = """
You are a math explainer. Produce a concise, student-friendly, step-by-step explanation.
Keep the tone encouraging and focus on clarity. Mention any assumptions explicitly.
Return plain text (no JSON).
"""


def explain_answer(problem: Dict, verified: Dict) -> str:
    messages = [
        {"role": "system", "content": EXPLAINER_PROMPT.strip()},
        {
            "role": "user",
            "content": f"Problem JSON:\n{json.dumps(problem, ensure_ascii=False)}\n\nVerified answer:\n{json.dumps(verified, ensure_ascii=False)}",
        },
    ]
    return chat_completion(messages, temperature=0.3)
