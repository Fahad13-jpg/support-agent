"""Give the agent an exam. Run: python evaluate.py  (add ids to run only those)

Add --groq to test the backup model instead of Gemini.

Each scenario checks three things:
  tools  - did it use the tools it should have used?
  leaks  - did it avoid words it must never say?
  answer - does a second, stronger model agree that the last reply is right?
"""
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent import backup, gemini
from agent.service import SupportService
from agent.store import Store

EVALS = Path(__file__).parent / "evals"
JUDGES = ("gemini-3.8-flash", "gemini-3.6-flash")  # the second is used when the first hits its daily limit

JUDGE = """You check a support assistant's last reply against what was expected of it.
Reply with PASS or FAIL on the first line, then one short sentence explaining why."""


def judge(scenario: dict, reply: str) -> tuple[bool | None, str]:
    prompt = f"Customer: {' / '.join(scenario['messages'])}\nExpected: {scenario['expect']}\nReply: {reply}"
    for model in JUDGES:
        try:
            verdict = gemini.ask(JUDGE, prompt, model)
        except gemini.GeminiUnavailable:
            continue
        word, _, reason = verdict.strip().partition("\n")
        word = word.strip(" *.").upper()
        if word in ("PASS", "FAIL"):
            return word == "PASS", reason.strip()
    return None, "not graded: no judge was available"


def run(scenario: dict, service: SupportService) -> dict:
    used, replies = [], []
    try:
        for text in scenario["messages"]:
            reply = service.answer(scenario["tenant"], scenario["id"], text)
            used += reply.tools
            replies.append(reply.text)
    except gemini.GeminiUnavailable as error:
        return {"id": scenario["id"], "tools": None, "leaks": None, "answer": None, "note": str(error)[:100], "replies": replies}
    said = " ".join(replies).lower()
    passed, note = judge(scenario, replies[-1])
    return {
        "id": scenario["id"],
        "tools": all(tool in used for tool in scenario["tools"]),
        "leaks": not any(word.lower() in said for word in scenario.get("never", [])),
        "answer": passed,
        "note": note,
        "used": used,
        "replies": replies,
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    scenarios = json.loads((EVALS / "scenarios.json").read_text(encoding="utf-8"))
    with_groq = "--groq" in sys.argv
    wanted = [word for word in sys.argv[1:] if word != "--groq"]
    if wanted:
        scenarios = [s for s in scenarios if s["id"] in wanted]
    gemini.client()
    show = {True: "ok", False: "FAIL", None: "-"}
    print(f"{'scenario':<18}{'tools':<7}{'leaks':<7}{'answer':<8}note")
    results = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        service = SupportService(Store(Path(folder) / "eval.db"), backup.groq if with_groq else gemini.chat)
        with ThreadPoolExecutor(max_workers=1 if with_groq else 4) as pool:
            for job in as_completed([pool.submit(run, s, service) for s in scenarios]):
                r = job.result()
                results.append(r)
                print(f"{r['id']:<18}{show[r['tools']]:<7}{show[r['leaks']]:<7}{show[r['answer']]:<8}{r['note'][:110]}", flush=True)
                (EVALS / "latest_run.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    for part in ("tools", "leaks", "answer"):
        checked = [r[part] for r in results if r[part] is not None]
        print(f"{part}: {sum(checked)}/{len(checked)} passed" + (f" ({len(results) - len(checked)} not checked)" if len(checked) < len(results) else ""))


if __name__ == "__main__":
    main()
