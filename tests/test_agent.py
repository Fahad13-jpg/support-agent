import json
from types import SimpleNamespace

import numpy as np
import pytest
from google.genai import types

from agent.graph import MAX_STEPS
from agent.knowledge import split_article
from agent.service import DATA, SupportService
from agent.store import Store


def word_vectors(texts):
    """A stand-in for the real model: texts sharing words get similar vectors."""
    vectors = np.full((len(texts), 256), 0.01, dtype=np.float32)
    for row, text in enumerate(texts):
        for word in text.lower().split():
            vectors[row, sum(map(ord, word)) % 256] += 1
    return vectors


def says(text):
    return SimpleNamespace(text=text, function_calls=None, usage_metadata=None)


def calls(name, **arguments):
    part = types.Part(function_call=types.FunctionCall(name=name, args=arguments))
    return SimpleNamespace(
        text=None,
        function_calls=[part.function_call],
        usage_metadata=SimpleNamespace(total_token_count=100),
        candidates=[SimpleNamespace(content=types.Content(role="model", parts=[part]))],
    )


@pytest.fixture
def make(tmp_path):
    """A service whose AI follows a script, with copies of the demo businesses."""
    for source in (DATA / "tenants").iterdir():
        target = tmp_path / "tenants" / source.name
        (target / "docs").mkdir(parents=True)
        for file in [*source.glob("*.json"), *source.glob("docs/*.md")]:
            (target / file.relative_to(source)).write_bytes(file.read_bytes())

    def build(*script):
        steps = iter(script)
        seen = []

        def chat(system, contents, tools):
            seen.append({"system": system, "contents": contents, "tools": [tool.name for tool in tools]})
            return next(steps)

        service = SupportService(Store(tmp_path / "test.db"), chat, word_vectors, tmp_path)
        return service, seen

    return build


def tool_result(seen):
    return seen[-1]["contents"][-1].parts[0].function_response.response


def test_article_is_split_by_heading():
    sections = split_article("# Returns\n\n## Window\n30 days.\n\n## Cost\nFree.\n")
    assert [(s.name, s.text) for s in sections] == [("Returns: Window", "30 days."), ("Returns: Cost", "Free.")]


def test_answer_uses_the_articles(make):
    service, seen = make(calls("search_help_center", query="delivery to Canada price"), says("15 USD"))
    reply = service.answer("trailpeak", "c1", "Shipping to Canada?")
    assert reply.text == "15 USD" and reply.tools == ["search_help_center"]
    assert any("Delivery to Canada" in article["text"] for article in tool_result(seen)["articles"])


def test_one_business_never_sees_another(make):
    service, seen = make(
        calls("search_help_center", query="Trailpeak tent warranty boots returns"), says("No."),
        calls("look_up_order", order_id="TP-1042", email="maya@example.com"), says("No."),
    )
    service.answer("brightsmile", "c1", "Tell me about Trailpeak")
    assert "trailpeak" not in json.dumps(tool_result(seen)).lower()
    assert "look_up_order" not in seen[0]["tools"]
    service.answer("brightsmile", "c1", "Where is order TP-1042?")  # the model tries a tool it was not given
    assert "order" not in tool_result(seen) and "maya" not in json.dumps(tool_result(seen))


@pytest.mark.parametrize(
    "order_id, email, found",
    [
        ("TP-1042", "maya@example.com", True),
        (" tp-1042 ", "Maya@Example.com", True),
        ("TP-1042", "omar@example.com", False),
        ("TP-9999", "maya@example.com", False),
    ],
)
def test_order_needs_the_matching_email(make, order_id, email, found):
    service, seen = make(calls("look_up_order", order_id=order_id, email=email), says("ok"))
    service.answer("trailpeak", "c1", "Where is it?")
    result = tool_result(seen)
    assert ("order" in result) is found
    if not found:
        assert result == {"error": "No order matches that number and email together."}


def test_hand_off_creates_one_ticket(make):
    ask = calls("hand_off_to_human", summary="Wants a refund", contact="maya@example.com")
    service, _ = make(ask, ask, says("Done"))
    reply = service.answer("trailpeak", "c1", "I want a person")
    tickets = service.store.overview("trailpeak")["tickets"]
    assert [ticket["id"] for ticket in tickets] == [reply.ticket]
    assert service.store.overview("brightsmile")["tickets"] == []


def test_endless_tool_use_ends_with_a_person(make):
    service, seen = make(*[calls("search_help_center", query="x")] * (MAX_STEPS + 1))
    reply = service.answer("trailpeak", "c1", "?")
    assert len(seen) == MAX_STEPS and reply.ticket in reply.text


def test_empty_reply_ends_with_a_person(make):
    service, _ = make(says(""))
    reply = service.answer("trailpeak", "c1", "?")
    assert reply.ticket and reply.ticket in reply.text


def test_wrong_arguments_do_not_crash(make):
    service, seen = make(calls("look_up_order", order="TP-1042"), says("ok"))
    service.answer("trailpeak", "c1", "?")
    assert tool_result(seen) == {"error": "Wrong arguments for this tool."}


def test_history_stays_in_its_own_conversation(make):
    service, seen = make(says("Hello Maya"), says("a"), says("b"), says("c"))
    service.answer("trailpeak", "c1", "I am Maya")
    for tenant, conversation, turns in (("trailpeak", "c1", 3), ("trailpeak", "c2", 1), ("brightsmile", "c1", 1)):
        service.answer(tenant, conversation, "Who am I?")
        assert len(seen[-1]["contents"]) == turns


def test_vectors_are_rebuilt_only_when_articles_change(make, tmp_path):
    make()
    folder = tmp_path / "tenants" / "trailpeak"
    before = (folder / "vectors.npz").read_bytes()
    make()
    assert (folder / "vectors.npz").read_bytes() == before
    (folder / "docs" / "new.md").write_text("# New\n\n## Topic\nText.", encoding="utf-8")
    make()
    assert (folder / "vectors.npz").read_bytes() != before
