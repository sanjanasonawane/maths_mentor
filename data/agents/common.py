import os
from typing import List, Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL_NAME = os.getenv("LLM_MODEL", "gpt-4o-mini")


def get_client() -> OpenAI:
    """Create a reusable OpenAI client."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Set it in .env.")
    return OpenAI(api_key=api_key)


def chat_completion(
    messages: List[dict],
    model: Optional[str] = None,
    temperature: float = 0.2,
) -> str:
    """Lightweight wrapper for chat completions."""
    client = get_client()
    model_name = model or MODEL_NAME
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content
