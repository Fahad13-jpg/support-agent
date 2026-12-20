"""What the agent can do. Every tool is tied to one business and one conversation.

The model only chooses a tool and its arguments. It never chooses the business, so no
message, however clever, can make it read another client's data.
"""
from google.genai import types

from agent.knowledge import Knowledge, Section
from agent.store import Store

TEXT = types.Type.STRING


def _declare(name: str, description: str, arguments: dict[str, str], optional: tuple = ()) -> types.FunctionDeclaration:
    return types.FunctionDeclaration(
        name=name,
        description=description,
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={key: types.Schema(type=TEXT, description=text) for key, text in arguments.items()},
            required=[key for key in arguments if key not in optional],
        ),
    )


SEARCH = _declare(
    "search_help_center",
    "Search the help articles. Use it before answering any question about policies, prices, products or services.",
    {"query": "What to look for, in a few English words. Translate it if the customer writes in another language."},
)
ORDER = _declare(
    "look_up_order",
    "Get the status of an order. Needs both the order number and the email used for it. Ask for whichever is missing.",
    {"order_id": "Order number, for example TP-1234", "email": "Email address used for the order"},
)
HAND_OFF = _declare(
    "hand_off_to_human",
    "Pass the conversation to the team. Use it when the customer asks for a person, is upset, needs a decision "
    "only staff can make, or when the help articles do not have the answer.",
    {"summary": "What the customer needs, in one or two sentences", "contact": "Customer's email or phone, if given"},
    optional=("contact",),
)


class Toolbox:
    def __init__(self, tenant: dict, knowledge: Knowledge, orders: list[dict], store: Store, conversation: str):
        self.tenant = tenant
        self.knowledge = knowledge
        self.orders = orders
        self.store = store
        self.conversation = conversation
        self.used: list[str] = []
        self.sources: list[Section] = []
        self.ticket: str | None = None
        self.declarations = [SEARCH, HAND_OFF] + ([ORDER] if tenant["has_orders"] else [])

    def run(self, name: str, arguments: dict) -> dict:
        allowed = {declaration.name for declaration in self.declarations}
        if name not in allowed:
            return {"error": f"There is no tool called {name}."}
        self.used.append(name)
        try:
            return getattr(self, name)(**arguments)
        except TypeError:  # the model left out an argument or invented one
            return {"error": "Wrong arguments for this tool."}

    def search_help_center(self, query: str) -> dict:
        found = self.knowledge.search(query)
        self.sources += [section for section in found if section not in self.sources]
        return {"articles": [{"title": section.name, "text": section.text} for section in found]}

    def look_up_order(self, order_id: str, email: str) -> dict:
        for order in self.orders:
            if order["order_id"] == order_id.strip().upper() and order["email"] == email.strip().lower():
                return {"order": order}
        # The same reply for a wrong number and a wrong email, so nobody can test which orders exist.
        return {"error": "No order matches that number and email together."}

    def hand_off_to_human(self, summary: str, contact: str = "") -> dict:
        if not self.ticket:
            self.ticket = self.store.open_ticket(self.tenant["id"], self.conversation, summary, contact)
        return {"ticket": self.ticket}
