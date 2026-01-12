import json
from typing import Dict

from .common import chat_completion

VERIFIER_PROMPT = """
You are a verifier agent. Check solver output for:
- mathematical correctness
- domain/topic consistency
- missing steps or unjustified leaps

Return JSON with:
- verified_answer (string)
- confidence (float between 0 and 1)
- needs_hitl (bool) set true if confidence < 0.6 or any serious doubt.
- issues (list of strings) describing concerns or assumptions.
"""


def verify_solution(problem: Dict, solver_output: Dict[str, str]) -> Dict:
    messages = [
        {"role": "system", "content": VERIFIER_PROMPT.strip()},
        {
            "role": "user",
            "content": f"Problem JSON:\n{json.dumps(problem, ensure_ascii=False)}\n\nSolver output:\n{json.dumps(solver_output, ensure_ascii=False)}",
        },
    ]
    response = chat_completion(messages, temperature=0.1)
    try:
        data = json.loads(response)
        return {
            "verified_answer": data.get("verified_answer", solver_output.get("raw_solution", "")),
            "confidence": float(data.get("confidence", 0)),
            "needs_hitl": bool(data.get("needs_hitl", False)),
            "issues": data.get("issues", []),
        }
    except Exception:
        return {
            "verified_answer": solver_output.get("raw_solution", ""),
            "confidence": 0.4,
            "needs_hitl": True,
            "issues": ["Verifier failed to parse response."],
        }
