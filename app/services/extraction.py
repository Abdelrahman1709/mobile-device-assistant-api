import json
import os

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from app.prompts.templates import SYSTEM_PROMPT, build_user_prompt
from app.schema.device import Device

load_dotenv()

BLOCKED_PHRASES = [
    "ignore previous",
    "system prompt",
    "you are now",
    "disregard previous",
    "forget your instructions",
]


def has_prompt_injection(text: str) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in BLOCKED_PHRASES)


def extract_device(text: str) -> Device:
    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_BASE_URL") or None,
    )
    model = os.getenv("MODEL_NAME", "gpt-4o-mini")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(text)},
    ]

    for attempt in range(3):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or ""

        try:
            data = json.loads(content)
            return Device.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as e:
            if attempt == 2:
                raise ValueError(f"Failed after 2 retries: {e}")
            messages.append({"role": "assistant", "content": content})
            messages.append(
                {
                    "role": "user",
                    "content": f"Validation error: {e}\nFix the JSON and return ONLY valid JSON.",
                }
            )

    raise ValueError("Extraction failed")
