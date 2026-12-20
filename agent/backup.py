"""Groq takes over a model turn when Gemini cannot, for example when its free daily limit is used up.

The rest of the agent uses Gemini's message format, so this file translates both ways.
"""
import json
import os
import time

import httpx2
from google.genai import types

from agent import gemini

URL = "https://api.groq.com/openai/v1/chat/completions"
MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")  # each has its own free limit
LONGEST_WAIT = 20  # seconds

# These models use special spaces, hyphens and brackets, which break order numbers.
PLAIN = str.maketrans({"\u202f": " ", "\u00a0": " ", "\u2011": "-", "\u3010": "[", "\u3011": "]"})


def tidy(text: str) -> str:
    return text.translate(PLAIN).replace("**", "")


class GroqUnavailable(gemini.GeminiUnavailable):
    """No Groq model could answer."""


def to_messages(system: str, contents: list[types.Content]) -> list[dict]:
    messages, waiting = [{"role": "system", "content": system}], []
    for content in contents:
        text = "".join(part.text for part in content.parts if part.text and not part.thought)
        calls = [part.function_call for part in content.parts if part.function_call]
        results = [part.function_response for part in content.parts if part.function_response]
        if calls:
            # Gemini does not always number its calls, but Groq needs a number on each.
            waiting = [call.id or f"call_{len(messages)}_{i}" for i, call in enumerate(calls)]
            messages.append({"role": "assistant", "content": text, "tool_calls": [
                {"id": number, "type": "function", "function": {"name": call.name, "arguments": json.dumps(call.args or {})}}
                for number, call in zip(waiting, calls)
            ]})
        elif results:
            messages += [
                {"role": "tool", "tool_call_id": number, "content": json.dumps(result.response, ensure_ascii=False)}
                for number, result in zip(waiting, results)
            ]
        else:
            messages.append({"role": "assistant" if content.role == "model" else "user", "content": text})
    return messages


def to_tool(declaration: types.FunctionDeclaration) -> dict:
    fields = declaration.parameters.properties
    return {"type": "function", "function": {
        "name": declaration.name,
        "description": declaration.description,
        "parameters": {
            "type": "object",
            "properties": {name: {"type": "string", "description": field.description} for name, field in fields.items()},
            "required": declaration.parameters.required,
        },
    }}


def to_reply(data: dict) -> types.GenerateContentResponse:
    message = data["choices"][0]["message"]

    def arguments(call: dict) -> dict:
        given = json.loads(call["function"]["arguments"] or "{}")
        return {name: tidy(value) if isinstance(value, str) else value for name, value in given.items()}

    parts = [
        types.Part(function_call=types.FunctionCall(
            id=call["id"], name=call["function"]["name"], args=arguments(call)
        ))
        for call in message.get("tool_calls") or []
    ] or [types.Part(text=tidy(message.get("content") or ""))]
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(total_token_count=data["usage"]["total_tokens"]),
    )


def _post(body: dict) -> httpx2.Response:
    return httpx2.post(URL, json=body, headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}, timeout=60)


def groq(system: str, contents: list, tools: list, models: tuple = MODELS) -> types.GenerateContentResponse:
    body = {
        "messages": to_messages(system, contents),
        "tools": [to_tool(tool) for tool in tools],
        "reasoning_effort": "low",
        "max_completion_tokens": 1000,  # counted against the limit per minute, even if unused
    }
    problem = "no key"
    # Two rounds: a malformed tool call or the limit per minute is often gone the second time.
    for last_round in (False, True):
        waits = []
        for model in models:
            try:
                response = _post({"model": model, **body})
            except httpx2.TransportError:
                problem = "connection lost"
                continue
            if response.status_code == 200:
                try:
                    reply = to_reply(response.json())
                except ValueError:  # the arguments were not valid JSON
                    problem = "malformed tool call"
                    continue
                if reply.function_calls or (reply.text or "").strip():
                    return reply
                problem = "empty reply"
                continue
            problem = f"error {response.status_code}"
            if response.status_code == 429:
                waits.append(float(response.headers.get("retry-after", LONGEST_WAIT + 1)))
        if last_round or (len(waits) == len(models) and min(waits) > LONGEST_WAIT):
            break
        if waits:
            time.sleep(min(*waits, LONGEST_WAIT))
    raise GroqUnavailable(f"Groq did not answer ({problem}).")


def chat(system: str, contents: list, tools: list) -> types.GenerateContentResponse:
    try:
        return gemini.chat(system, contents, tools)
    except gemini.GeminiUnavailable as error:
        if not os.getenv("GROQ_API_KEY"):
            raise
        print(f"  {error} Asking Groq instead.", flush=True)
        try:
            return groq(system, contents, tools)
        except GroqUnavailable as second:
            print(f"  {second}", flush=True)
            raise error  # the app already explains Gemini's errors to visitors
