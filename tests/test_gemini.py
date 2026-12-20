import httpx2
import pytest
from google.genai import errors

from agent import gemini


@pytest.mark.parametrize(
    "error, tries, raised",
    [
        (httpx2.RemoteProtocolError("dropped"), 3, "GeminiUnavailable"),
        (errors.APIError(503, {"error": {"message": "busy"}}), 3, "GeminiUnavailable"),
        (errors.APIError(400, {"error": {"message": "bad"}}), 1, "GeminiUnavailable"),
        (errors.APIError(429, {"error": {"message": "PerDay limit"}}), 1, "DailyLimitReached"),
    ],
)
def test_only_temporary_problems_are_retried(monkeypatch, error, tries, raised):
    monkeypatch.setattr(gemini.time, "sleep", lambda seconds: None)
    calls = []

    def fail():
        calls.append(1)
        raise error

    with pytest.raises(gemini.GeminiUnavailable) as caught:
        gemini._retry(fail, attempts=3)
    assert len(calls) == tries and type(caught.value).__name__ == raised


def test_missing_key_does_not_stop_the_server(monkeypatch):
    monkeypatch.setattr(gemini, "_client", None)
    monkeypatch.setattr(gemini, "load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(gemini.GeminiUnavailable):
        gemini.client()
