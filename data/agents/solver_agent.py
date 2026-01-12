import json
from typing import Any, Dict, List, Optional

import sympy as sp

from .common import chat_completion

SOLVER_PROMPT = """
You are a math solver agent. You are given:
- structured problem JSON
- retrieved context passages (from textbooks/notes)

Steps:
1) Understand the task and restate key goal.
2) Use the provided context when helpful; if irrelevant, ignore it.
3) Attempt a symbolic/numeric calculation where possible.
4) Return a concise final answer plus essential steps.
Return only JSON with keys: raw_solution (string), reasoning (string).
Do not fabricate citations. If the problem is unsolvable with given info, state what is missing.
"""


def attempt_python_math(problem_text: str) -> Optional[str]:
    """Try a light-weight symbolic solve for simple equations."""
    try:
        if "=" in problem_text:
            left, right = problem_text.split("=", 1)
            expr = sp.Eq(sp.sympify(left), sp.sympify(right))
            symbols = list(expr.free_symbols)
            if symbols:
                sol = sp.solve(expr, symbols[0])
                return f"{symbols[0]} = {sol}"
        # If it's just an expression, try to simplify
        expr = sp.sympify(problem_text)
        simplified = sp.simplify(expr)
        return str(simplified)
    except Exception:
        return None


def solve_problem(structured: Dict[str, Any], retrieved_chunks: List[str]) -> Dict[str, str]:
    python_hint = attempt_python_math(structured.get("problem_text", ""))
    context_blob = "\n---\n".join(retrieved_chunks) if retrieved_chunks else "No relevant context."
    assistant_content = f"Python_hint: {python_hint}" if python_hint else "Python_hint: none"

    messages = [
        {"role": "system", "content": SOLVER_PROMPT.strip()},
        {
            "role": "user",
            "content": f"Problem JSON:\n{json.dumps(structured, ensure_ascii=False)}\n\nContext:\n{context_blob}",
        },
        {"role": "assistant", "content": assistant_content},
    ]
    response = chat_completion(messages, temperature=0.2)
    try:
        data = json.loads(response)
        return {
            "raw_solution": data.get("raw_solution", response),
            "reasoning": data.get("reasoning", ""),
            "python_hint": python_hint,
        }
    except json.JSONDecodeError:
        return {"raw_solution": response, "reasoning": "", "python_hint": python_hint}
