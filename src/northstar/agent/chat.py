"""Talk to the agent: type a customer message, read the reply and how the chat was routed.

    python -m northstar.agent.chat                                  # a conversation in the terminal (needs a key)
    python -m northstar.agent.chat --message "Can I book an oil change for Friday?" --message "Last name Cox, plate CFEC 566"
    python -m northstar.agent.chat --router sonnet                  # or: haiku (default), finetuned
    python -m northstar.agent.chat --from-chat v3_0012               # a chat from the dataset, replayed (no key)

It runs the same agent as the evaluation: the input check, the router, then the fixed reply for safety, legal
and attack chats or the specialist desk with its tools on the mock dealer system, then the output check.
After each reply it prints what the router decided (request type, person needed and why, language, confidence),
where the chat went (desk, fast path, or the person and queue it was handed to), what it cost and how long it took.

A new message needs live model calls: put OPENROUTER_API_KEY in .env (see .env.example). The spending limit in
config/settings.yaml applies. Without a key only recorded calls answer: --from-chat replays any dataset chat for
free. The key is never printed or logged. Customers in the mock dealer system are synthetic: to be verified, use a
last name and plate from data/dms/customers.json and vehicles.json (for example Cox, CFEC 566).

--router finetuned runs the fine-tuning study's router (XLM-RoBERTa with LoRA, on CPU; needs
requirements-finetune.txt and downloads xlm-roberta-base, about 1 GB, the first time). The desks still need a key.
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from typing import Optional

from northstar.agent.pipeline import Pipeline, PipelineResult
from northstar.agent.router import Router, turns_from_row
from northstar.data import load_conversations
from northstar.dms.store import DealerSystem
from northstar.llm import BudgetExceeded, CacheMiss, LLMClient

ROUTERS = ("haiku", "sonnet", "finetuned")


def build_pipeline(router: str = "haiku", client: Optional[LLMClient] = None) -> Pipeline:
    client = client or LLMClient()
    if router == "haiku":
        r = Router(client=client)                      # the recommended router (settings: small tier, prompt v3)
    elif router == "sonnet":
        r = Router(client=client, model="large")
    elif router == "finetuned":
        from northstar.finetune.study.handover_router import TunedRouter   # needs torch, transformers, peft
        r = TunedRouter()
    else:
        raise ValueError(f"router must be one of {ROUTERS}")
    return Pipeline(client=client, router=r)


def summary(res: PipelineResult) -> dict:
    """What happened to one customer message, in plain fields."""
    route, reply = res.route, res.reply
    handoff = reply.handoff
    return dict(
        request_type=route.request_type.value,
        person_needed=bool(route.needs_escalation),
        reason=route.escalation_reason.value,
        language=route.language.value,
        confidence=round(float(route.confidence), 2),
        path=res.path,
        action=reply.action.value,
        handed_to=f"{handoff.queue} ({handoff.urgency.value})" if handoff else "",
        verified=bool(res.verified),
        checks=list(res.guard_flags or []),
        reply=reply.text,
        cost_usd=round(float(res.cost_usd), 5),
        seconds=round(float(res.latency_ms) / 1000, 2),
    )


def show(s: dict, total_usd: float) -> None:
    person = f"yes ({s['reason']})" if s["person_needed"] else "no"
    went = s["handed_to"] and f"a person, {s['handed_to']}" or (
        "fixed reply" if s["path"] in ("fast_path", "out_of_scope") else f"{s['path']} desk")
    print(f"\nAgent: {s['reply']}\n")
    print(f"  router: {s['request_type']} | person needed: {person} | {s['language']} | confidence {s['confidence']}")
    print(f"  went to: {went} | action: {s['action']}" + (" | customer verified" if s["verified"] else ""))
    if s["checks"]:
        print(f"  checks that fired: {', '.join(s['checks'])}")
    print(f"  {s['seconds']} s, ${s['cost_usd']:.5f} (this chat so far ${total_usd:.5f})\n")


class Chat:
    """One conversation: the turns so far and the mock dealer system the desks' tools work on."""

    def __init__(self, router: str = "haiku", client: Optional[LLMClient] = None):
        self.pipeline = build_pipeline(router, client)
        self.id = f"chat_{uuid.uuid4().hex[:8]}"
        self.turns: list[tuple[str, str]] = []
        self.dms = DealerSystem()
        self.total_usd = 0.0

    def say(self, message: str) -> dict:
        self.turns.append(("customer", message))
        res = self.pipeline.handle(self.id, list(self.turns), self.dms)
        self.turns.append(("agent", res.reply.text))
        self.total_usd += float(res.cost_usd)
        return summary(res)


def replay_dataset_chat(chat_id: str, router: str = "haiku", client: Optional[LLMClient] = None) -> dict:
    """The agent's answer to a chat from the dataset (its turns as written), as the evaluation ran it."""
    rows = load_conversations()
    row = rows[rows["id"] == chat_id]
    if row.empty:
        raise SystemExit(f"No chat {chat_id!r} in data/conversations/conversations.csv")
    row = row.iloc[0]
    pl = build_pipeline(router, client)
    res = pl.handle(chat_id, turns_from_row(row), DealerSystem(), language_hint=row["language"])
    out = summary(res)
    out["chat"] = [{"who": w, "text": t} for w, t in turns_from_row(row)]
    return out


def _explain(err: Exception) -> str:
    if isinstance(err, CacheMiss):
        return ("No live model calls without a key: put OPENROUTER_API_KEY in .env (see .env.example), "
                "or replay a dataset chat with --from-chat <id>.")
    if isinstance(err, BudgetExceeded):
        return "The spending limit in config/settings.yaml was reached."
    return f"{type(err).__name__}: {err}"


def main(argv: Optional[list[str]] = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Talk to the Northstar Motors service agent.")
    ap.add_argument("--router", default="haiku", choices=ROUTERS, help="haiku (recommended), sonnet or finetuned")
    ap.add_argument("--message", action="append", help="a customer message; repeat for a multi-turn chat")
    ap.add_argument("--from-chat", help="replay a chat from the dataset by id (no key needed)")
    ap.add_argument("--json", action="store_true", help="print the results as JSON (for scripts and tests)")
    a = ap.parse_args(argv)

    if a.from_chat:
        try:
            out = replay_dataset_chat(a.from_chat, a.router)
        except (CacheMiss, BudgetExceeded) as err:
            print(_explain(err)); return 1
        if a.json:
            print(json.dumps(out, ensure_ascii=False, indent=1))
        else:
            for t in out["chat"]:
                print(f"{t['who'].capitalize()}: {t['text']}")
            show(out, out["cost_usd"])
        return 0

    chat = Chat(a.router)
    mode = chat.pipeline.client.mode
    if a.message:
        results = []
        for m in a.message:
            try:
                s = chat.say(m)
            except (CacheMiss, BudgetExceeded) as err:
                print(_explain(err)); return 1
            results.append({"customer": m, **s})
            if not a.json:
                print(f"You: {m}"); show(s, chat.total_usd)
        if a.json:
            print(json.dumps(results, ensure_ascii=False, indent=1))
        return 0

    print(f"Northstar Motors service chat ({a.router} router, {mode} mode). Type a message; /new starts over, /quit ends.")
    if mode != "live":
        print("No key found: only recorded calls can answer. Put OPENROUTER_API_KEY in .env to talk to the live agent.")
    while True:
        try:
            msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); return 0
        if not msg:
            continue
        if msg in ("/quit", "/exit"):
            return 0
        if msg == "/new":
            chat = Chat(a.router); print("New conversation.\n"); continue
        try:
            show(chat.say(msg), chat.total_usd)
        except (CacheMiss, BudgetExceeded) as err:
            print(_explain(err))


if __name__ == "__main__":
    raise SystemExit(main())
