import json
from typing import Any, Dict

from pydantic import BaseModel, Field, ValidationError

from .common import chat_completion


class ParsedProblem(BaseModel):
    problem_text: str
    topic: str
    variables: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    notes: str | None = None


PARSER_INSTRUCTIONS = """
You are a parser agent that cleans noisy math problem text and extracts structured fields.
- Remove OCR/ASR artifacts.
- Keep numbers and mathematical expressions intact.
- If key information is missing or ambiguous, set needs_clarification to true and describe missing pieces in notes.
Return ONLY JSON with keys: problem_text, topic, variables (list), constraints (list), needs_clarification (bool), notes (string or null).
"""


def parse_problem(raw_text: str) -> ParsedProblem:
    """Call the LLM to produce a structured problem JSON."""
    messages = [
        {"role": "system", "content": PARSER_INSTRUCTIONS.strip()},
        {"role": "user", "content": raw_text},
    ]
    response = chat_completion(messages)
    try:
        data: Dict[str, Any] = json.loads(response)
        return ParsedProblem(**data)
    except (json.JSONDecodeError, ValidationError):
        # Fallback: return minimal structure
        return ParsedProblem(
            problem_text=raw_text.strip(),
            topic="unknown",
            variables=[],
            constraints=[],
            needs_clarification=True,
            notes="Parser failed to produce valid JSON; requires manual clarification.",
        )
