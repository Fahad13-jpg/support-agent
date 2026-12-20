"""Answer one customer message: load the history, run the graph, save the result."""
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from google.genai import types

from agent import gemini
from agent.embed import embed
from agent.graph import build_graph
from agent.knowledge import load_knowledge
from agent.store import Store
from agent.tools import Toolbox

DATA = Path(__file__).parent.parent / "data"


@dataclass
class Reply:
    text: str
    tools: list[str]
    sources: list[str]
    ticket: str | None
    seconds: float


def message(role: str, text: str) -> types.Content:
    return types.Content(role=role, parts=[types.Part(text=text)])


class SupportService:
    def __init__(self, store: Store, chat: Callable = gemini.chat, embed: Callable = embed, data: Path = DATA):
        self.store = store
        self.chat = chat
        self.tenants, self.knowledge, self.orders = {}, {}, {}
        for folder in sorted((data / "tenants").iterdir()):
            tenant = json.loads((folder / "tenant.json").read_text(encoding="utf-8"))
            orders = folder / "orders.json"
            self.tenants[tenant["id"]] = tenant
            self.knowledge[tenant["id"]] = load_knowledge(folder, embed)
            self.orders[tenant["id"]] = json.loads(orders.read_text(encoding="utf-8")) if orders.exists() else []

    def answer(self, tenant: str, conversation: str, question: str) -> Reply:
        start = time.perf_counter()
        toolbox = Toolbox(
            self.tenants[tenant], self.knowledge[tenant], self.orders[tenant], self.store, conversation
        )
        contents = []
        for past in self.store.history(tenant, conversation):
            contents += [message("user", past["question"]), message("model", past["answer"])]
        contents.append(message("user", question))

        state = build_graph(toolbox, self.chat).invoke(
            {"contents": contents, "steps": 0, "tokens": 0, "answer": ""}
        )
        seconds = round(time.perf_counter() - start, 1)
        self.store.save_message(
            tenant, conversation, question, state["answer"], toolbox.used, seconds, state["tokens"]
        )
        sources = [section.name for section in toolbox.sources]
        return Reply(state["answer"], toolbox.used, sources, toolbox.ticket, seconds)
