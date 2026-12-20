# Multi-Business Support Agent

**Live demo: https://support-agent-cyan-beta.vercel.app**

The first message after a quiet spell takes longer, and demo chats and tickets are erased regularly. It runs on free quotas.

An AI support agent that answers from a company's own help articles, checks orders, and passes
the customer to a person when it should. One installation serves several businesses, and none
can see another's data. Both demo businesses are fictional.

```
message -> model -> needs information? -> tools -> model -> ... -> reply
                                           |- search the help articles (meaning + keywords)
                                           |- look up an order (number AND email must match)
                                           |- open a ticket for the team
```

## What makes it safe to put in front of customers

| Risk | What stops it |
|---|---|
| One client sees another's data | Each business has its own index and tools, chosen by the server and never by the AI |
| Someone fishes for other people's orders | Number and email must both match, and every failure gives the same reply |
| "Ignore your instructions" messages | The checks are in code, so a tricked model still cannot skip them |
| Invented policies | It answers from the articles and offers a person when they have no answer |
| Endless loops or empty replies | Five steps at most, then a ticket is opened automatically |
| One visitor uses up the quota | Limited messages per visitor |
| The AI service is down or its daily limit is reached | Groq takes over, even in the middle of a conversation |

Not included: customer login, encryption of stored chats, automatic deletion of old chats.
A real deployment needs these, and orders would come from the client's shop system.

## Run it (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env       # paste your free Gemini key, and choose an admin password
.venv\Scripts\python -m uvicorn app:app
```

Open http://127.0.0.1:8000 for the chat and http://127.0.0.1:8000/admin for tickets and usage.

```powershell
.venv\Scripts\python -m pytest      # no AI calls
.venv\Scripts\python evaluate.py    # 17 scenarios against the real model (add --groq to test the backup)
```

## Add a business

Create `data/tenants/<id>/` with a `tenant.json` and a `docs/` folder of Markdown articles,
using `## ` for each topic. No code changes are needed.

## Results

17 live scenarios, December 2026: right tools 17/17, nothing leaked 17/17, right reply 17/17.

- The replies in that run were checked by hand, because the AI judge had used up its free daily
  limit. In the run before it, the judge passed all 9 replies it could grade.
- Reading the other 8 replies of that earlier run showed two failures, now fixed. The agent said
  "we do not rent out tents" when the articles never mention rental, and it searched in Spanish
  with an English-only search model, so it missed an answer it had.
- The Groq backup model, tested alone on the same scenarios and graded by hand: right tools 17/17,
  nothing leaked 17/17, right reply 16/17. It opened a ticket for an off-topic request.
- The fixes were made after seeing these scenarios, so 17/17 is not a prediction for new questions.

## Built with

Python, LangGraph, FastAPI, Gemini (free tier) with Groq as backup, bge-small embeddings on the CPU, BM25, SQLite.
