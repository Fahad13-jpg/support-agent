"""The only file that talks to Gemini."""
import os
import threading
import time

import httpx2  # the HTTP library google-genai uses
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

CHAT_MODEL = "gemini-3.5-flash-lite"
TIMEOUT = 90_000  # milliseconds

_client = None
_client_lock = threading.Lock()


class GeminiUnavailable(RuntimeError):
    """Gemini could not be used, even after trying again."""


class DailyLimitReached(GeminiUnavailable):
    """The free quota for today is used up, so waiting a few seconds cannot help."""


def client() -> genai.Client:
    global _client
    with _client_lock:
        if _client is None:
            load_dotenv()
            key = os.getenv("GEMINI_API_KEY")
            if not key:
                raise GeminiUnavailable("No GEMINI_API_KEY found. Copy .env.example to .env and add your free key.")
            _client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=TIMEOUT))
    return _client


def _retry(call, attempts: int = 4):
    """Try again after short waits when Gemini is busy or the connection drops."""
    for attempt in range(attempts):
        try:
            return call()
        except errors.APIError as error:
            if error.code == 429 and "PerDay" in str(error):
                raise DailyLimitReached("Free daily Gemini limit reached. Try again tomorrow.") from error
            if error.code != 429 and error.code < 500:
                raise GeminiUnavailable(f"Gemini refused the request ({error.code}).") from error
            problem, cause = f"error {error.code}", error
        except httpx2.TransportError as error:
            problem, cause = "connection lost", error
        if attempt == attempts - 1:
            raise GeminiUnavailable(f"Gemini did not respond ({problem}).") from cause
        wait = 4 * 2**attempt
        print(f"  Gemini: {problem}; retrying in {wait}s", flush=True)
        time.sleep(wait)


def chat(system: str, contents: list, tools: list[types.FunctionDeclaration]):
    """One model turn. The reply holds either text or requests to call tools."""
    return _retry(lambda: client().models.generate_content(
        model=CHAT_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=tools)] if tools else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        ),
    ))


def ask(system: str, prompt: str, model: str) -> str:
    """A single question without tools, used for grading."""
    response = _retry(lambda: client().models.generate_content(
        model=model, contents=prompt, config=types.GenerateContentConfig(system_instruction=system)
    ))
    return response.text or ""
