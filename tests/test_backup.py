import json

import httpx2
import pytest
from google.genai import types

from agent import backup, gemini
from agent.service import message
from agent.tools import HAND_OFF, SEARCH


def reply(**fields):
    return httpx2.Response(200, json={"choices": [{"message": fields}], "usage": {"total_tokens": 7}})


def tool_call(arguments):
    return reply(tool_calls=[{"id": "c1", "type": "function", "function": {"name": "search_help_center", "arguments": arguments}}])


@pytest.fixture
def groq(monkeypatch):
    """Gemini's daily limit is reached, and Groq gives the replies listed by the test."""
    def used_up(*arguments):
        raise gemini.DailyLimitReached("used up")

    replies, sent = [], []

    def post(body):
        sent.append(body)
        return replies.pop(0)

    monkeypatch.setattr(gemini, "chat", used_up)
    monkeypatch.setenv("GROQ_API_KEY", "fake")
    monkeypatch.setattr(backup, "_post", post)
    monkeypatch.setattr(backup.time, "sleep", lambda seconds: None)
    return replies, sent


def ask():
    return backup.chat("rules", [message("user", "Are you open?")], [SEARCH, HAND_OFF])


def test_a_tool_request_is_translated_back(groq):
    groq[0].append(tool_call('{"query": "hours"}'))
    call = ask().function_calls[0]
    assert (call.name, call.args) == ("search_help_center", {"query": "hours"})


def test_a_conversation_started_by_gemini_can_go_on(groq):
    contents = [
        message("user", "Are you open?"),
        types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name="search_help_center", args={"query": "hours"}))]),
        types.Content(role="user", parts=[types.Part(function_response=types.FunctionResponse(name="search_help_center", response={"articles": []}))]),
    ]
    _, question, call, result = backup.to_messages("rules", contents)
    assert question == {"role": "user", "content": "Are you open?"}
    assert call["tool_calls"][0]["id"] == result["tool_call_id"]
    assert json.loads(result["content"]) == {"articles": []}


def test_optional_arguments_stay_optional():
    assert backup.to_tool(HAND_OFF)["function"]["parameters"]["required"] == ["summary"]


@pytest.mark.parametrize("bad", [httpx2.Response(400), httpx2.Response(429), tool_call("{broken"), reply(content="")])
def test_second_model_helps_the_first(groq, bad):
    groq[0].extend([bad, reply(content="We are open.")])
    assert ask().text == "We are open."
    assert [body["model"] for body in groq[1]] == list(backup.MODELS)


def test_visitors_see_the_daily_limit_when_both_are_used_up(groq):
    groq[0].extend([httpx2.Response(429, headers={"retry-after": "800"})] * 2)
    with pytest.raises(gemini.DailyLimitReached):
        ask()


def test_works_without_a_groq_key(groq, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(gemini.DailyLimitReached):
        ask()


def test_special_characters_do_not_break_order_numbers(groq):
    groq[0].extend([tool_call('{"order_id": "TP\u20111042"}'), reply(content="Order **TP\u20111042** has shipped.")])
    assert ask().function_calls[0].args == {"order_id": "TP-1042"}
    assert ask().text == "Order TP-1042 has shipped."
