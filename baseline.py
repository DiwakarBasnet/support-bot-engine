#!/usr/bin/env python3
"""
Baseline reply engine for the Pulse Fitness Nepal support bot.

This code works. It is also the thing you are being asked to replace.

It is a faithful, simplified copy of a real production shape: five provider
calls per inbound message, naive retrieval, full conversation history pasted
into every prompt, and token usage summed into a single number per message so
that nobody can tell which step costs what.

Please read it before you change anything, and run it before you change
anything. The numbers it prints are the numbers you have to beat.

Usage:
    python baseline.py --mock                 # no API key needed, fake replies
    python baseline.py                        # full run, 60 messages
    python baseline.py --limit 5              # first 5 messages
    python baseline.py --out results/baseline_outputs.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).parent
KB_DIR = ROOT / "kb"
CONVERSATIONS = ROOT / "conversations.jsonl"

# Hardcoded on purpose. There is no routing and no fallback.
OPENAI_MODEL = "gpt-4o"
ANTHROPIC_MODEL = "claude-sonnet-5"

MAX_REPLY_CHARS = 300


# --------------------------------------------------------------------------
# Provider plumbing
# --------------------------------------------------------------------------

@dataclass
class Usage:
    """Token usage, summed. Note what is missing: which call it came from."""
    total_tokens: int = 0
    calls: int = 0

    def add(self, n: int) -> None:
        self.total_tokens += n
        self.calls += 1


class Provider:
    """Thin wrapper over whichever SDK you have a key for."""

    def __init__(self, mock: bool = False) -> None:
        self.mock = mock
        self.name = "mock"
        self.model = "mock"
        if mock:
            return

        requested = os.environ.get("PROVIDER", "").strip().lower()
        has_openai = bool(os.environ.get("OPENAI_API_KEY"))
        has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY"))

        if requested == "openai" or (not requested and has_openai):
            if not has_openai:
                sys.exit("PROVIDER=openai but OPENAI_API_KEY is not set.")
            from openai import OpenAI

            self.name = "openai"
            self.model = os.environ.get("OPENAI_MODEL", OPENAI_MODEL)
            self._client = OpenAI()
        elif requested == "anthropic" or (not requested and has_anthropic):
            if not has_anthropic:
                sys.exit("PROVIDER=anthropic but ANTHROPIC_API_KEY is not set.")
            import anthropic

            self.name = "anthropic"
            self.model = os.environ.get("ANTHROPIC_MODEL", ANTHROPIC_MODEL)
            self._client = anthropic.Anthropic(
                api_key=os.environ["ANTHROPIC_API_KEY"],
                base_url="https://api.miraiapi.com",
            )
        else:
            sys.exit(
                "No provider key found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY, "
                "or run with --mock."
            )

    def complete(self, prompt: str, usage: Usage, temperature: float = 0.7) -> str:
        if self.mock:
            usage.add(_approx_tokens(prompt) + 40)
            return _mock_reply(prompt)

        if self.name == "openai":
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}],
            )
            usage.add(resp.usage.total_tokens if resp.usage else 0)
            return (resp.choices[0].message.content or "").strip()

        resp = self._client.messages.create(
            model=self.model,
            max_tokens=1024,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        usage.add(resp.usage.input_tokens + resp.usage.output_tokens)
        return "".join(b.text for b in resp.content if b.type == "text").strip()


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


_DEVANAGARI = re.compile(r"[ऀ-ॿ]")


def _mock_reply(prompt: str) -> str:
    """Just enough shape that the pipeline runs end to end without a key.

    The mock is crude, but it does branch on script, so a --mock run gives you
    a realistic count of how many provider calls this pipeline would make.
    """
    if '"phone"' in prompt:
        return '{"name": null, "phone": null, "preferred_branch": null}'
    if "Reply with only the language name" in prompt:
        return "nepali" if _DEVANAGARI.search(prompt) else "english"
    if "Rewrite the reply" in prompt or "Translate the reply" in prompt:
        return "[mock rewrite] " + prompt[-120:].replace(chr(10), " ")
    return (
        "[mock reply] This is a placeholder answer produced without an API call. "
        "It is intentionally longer than the 300 character limit so the brevity "
        "rewrite step fires, which is what happens on most real replies from "
        "this baseline too. Replace this pipeline with something you would be "
        "willing to defend in a production review."
    )


# --------------------------------------------------------------------------
# Naive retrieval: whole-document keyword overlap, no normalisation
# --------------------------------------------------------------------------

def load_kb() -> list[tuple[str, str]]:
    docs = []
    for path in sorted(KB_DIR.glob("*.md")):
        docs.append((path.name, path.read_text(encoding="utf-8")))
    return docs


def chunk(text: str, size: int = 800) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)] or [""]


_WORD = re.compile(r"\w+", re.UNICODE)


def retrieve(query: str, kb: list[tuple[str, str]], top_k: int = 5) -> list[str]:
    q = set(w.lower() for w in _WORD.findall(query))
    scored = []
    for name, text in kb:
        for i, c in enumerate(chunk(text)):
            words = set(w.lower() for w in _WORD.findall(c))
            overlap = len(q & words)
            if overlap:
                scored.append((overlap, f"[{name}#{i}]\n{c}"))
    scored.sort(key=lambda x: -x[0])
    return [c for _, c in scored[:top_k]]


# --------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------

EXTRACT_PROMPT = """You are a data extraction assistant.
Extract the customer's details from the message below.
Return JSON only: {"name": "<name or null>", "phone": "<number or null>", "preferred_branch": "<Thamel|Baluwatar|Jhamsikhel or null>"}

Conversation so far:
%s

Customer message: %s
"""

LANGUAGE_PROMPT = """What language is this message written in?
Reply with only the language name in lowercase, nothing else.

Message: %s
"""

REPLY_PROMPT = """You are a helpful customer support assistant for Pulse Fitness Nepal, a gym with branches in Thamel, Baluwatar and Jhamsikhel.

Answer the customer using the knowledge base below.

Knowledge base:
%s

Conversation so far:
%s

Customer message: %s

Reply:
"""

SHORTEN_PROMPT = """Rewrite the reply below so it is under 300 characters. Keep the meaning.

Reply: %s
"""

TRANSLATE_PROMPT = """Translate the reply below into %s. Output only the translation.

Reply: %s
"""


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------

@dataclass
class Contact:
    name: str | None = None
    phone: str | None = None
    preferred_branch: str | None = None

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "phone": self.phone,
            "preferred_branch": self.preferred_branch,
        }


@dataclass
class Conversation:
    history: list[dict] = field(default_factory=list)
    contact: Contact = field(default_factory=Contact)


def format_history(history: list[dict]) -> str:
    # The whole history, every time, in every call.
    return "\n".join(f"{m['role']}: {m['text']}" for m in history) or "(none)"


def extract_fields(provider: Provider, conversation: Conversation, message: str, usage: Usage) -> dict:
    prompt = EXTRACT_PROMPT % (format_history(conversation.history), message)
    raw = provider.complete(prompt, usage, temperature=0.7)
    try:
        return json.loads(raw)
    except Exception:
        return {}


def detect_language(provider: Provider, message: str, usage: Usage) -> str:
    return provider.complete(LANGUAGE_PROMPT % message, usage).lower().strip(" .")


def generate_reply(provider: Provider, context: list[str], conversation: Conversation, message: str, usage: Usage) -> str:
    prompt = REPLY_PROMPT % (
        "\n\n".join(context) if context else "(no documents matched)",
        format_history(conversation.history),
        message,
    )
    return provider.complete(prompt, usage)


def handle_message(provider: Provider, kb: list[tuple[str, str]], conversation: Conversation, message: str) -> dict:
    usage = Usage()
    t0 = time.perf_counter()

    fields = extract_fields(provider, conversation, message, usage)
    # Written straight through, with no validation and no guard on overwrite.
    for key in ("name", "phone", "preferred_branch"):
        value = fields.get(key)
        if value:
            setattr(conversation.contact, key, value)

    context = retrieve(message, kb)
    reply = generate_reply(provider, context, conversation, message, usage)

    language = detect_language(provider, message, usage)
    if language and language != "english":
        reply = provider.complete(TRANSLATE_PROMPT % (language, reply), usage)

    if len(reply) > MAX_REPLY_CHARS:
        reply = provider.complete(SHORTEN_PROMPT % reply, usage)

    return {
        "reply": reply,
        "lead_fields": conversation.contact.as_dict(),
        "detected_language": language,
        "retrieved": [c.split("\n", 1)[0] for c in context],
        # One number for the whole turn. Good luck attributing it.
        "total_tokens": usage.total_tokens,
        "provider_calls": usage.calls,
        "latency_s": round(time.perf_counter() - t0, 3),
    }


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Run the baseline over conversations.jsonl")
    ap.add_argument("--mock", action="store_true", help="run without an API key")
    ap.add_argument("--limit", type=int, default=0, help="only the first N messages")
    ap.add_argument("--out", default="results/baseline_outputs.jsonl")
    args = ap.parse_args()

    provider = Provider(mock=args.mock)
    kb = load_kb()
    records = [json.loads(line) for line in CONVERSATIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        records = records[: args.limit]

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for i, rec in enumerate(records, 1):
            conversation = Conversation(history=list(rec.get("history") or []))
            result = handle_message(provider, kb, conversation, rec["message"])
            result["id"] = rec["id"]
            results.append(result)
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(f"[{i}/{len(records)}] {rec['id']}  "
                  f"calls={result['provider_calls']}  "
                  f"tokens={result['total_tokens']}  "
                  f"{result['latency_s']}s")

    calls = [r["provider_calls"] for r in results]
    tokens = [r["total_tokens"] for r in results]
    lat = sorted(r["latency_s"] for r in results)

    print()
    print(f"provider      : {provider.name} / {provider.model}")
    print(f"messages      : {len(results)}")
    print(f"provider calls: {sum(calls)} total, {statistics.mean(calls):.2f} per message")
    print(f"tokens        : {sum(tokens)} total, {statistics.mean(tokens):.0f} per message")
    print(f"latency       : mean {statistics.mean(lat):.2f}s, "
          f"p95 {lat[max(0, int(0.95 * len(lat)) - 1)]:.2f}s")
    print()
    print("Cost: unknown. Token usage is summed per turn, so this script cannot")
    print("tell you what any individual step cost. That is one of the problems.")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
