"""The prompt strategies being compared, and the two automatic optimizers.

- classify() turns an (instruction, demos, ticket) into a predicted team.
- evaluate() scores an (instruction, demos) pair on a set of tickets.
- bootstrap_demos() is DSPy-style few-shot selection: try several random demo subsets from the dev
  pool, keep the one that scores best on dev.
- search_instructions() is APE/OPRO-style instruction search: ask the model to *write* candidate
  instructions for the task, score each on dev, keep the best.

Both optimizers only ever touch the dev pool; the winning prompt is then scored once on held-out test.
"""
from __future__ import annotations

import random
import re

from .data import TEAMS, Ticket

BASELINE_INSTRUCTION = (
    f"Route this support ticket to exactly one team: {', '.join(TEAMS)}. "
    "Reply with only the team name."
)

# A carefully hand-written instruction that states the org-specific conventions.
HAND_TUNED_INSTRUCTION = (
    "Route the support ticket to exactly one team, using these organization rules:\n"
    "- Security: anything about login, passwords, 2FA, SSO, account lockouts, or suspicious/"
    "unauthorized access — even if it mentions a deploy or outage.\n"
    "- DataPlatform: anything about dashboards, reports, data exports, metrics, or data pipelines — "
    "even if the complaint is about speed or shows a wrong number.\n"
    "- Billing: invoices, charges, refunds, receipts, plans, seats, and subscriptions.\n"
    "- Infra: outages, latency, servers, clusters, gateways, CDNs, and deployments that are NOT about "
    "login or dashboards.\n"
    "- Success: onboarding, how-to questions, training, and feature requests.\n"
    f"Teams: {', '.join(TEAMS)}. Reply with only the team name."
)

META_PROMPT = (
    "I am building a classifier that routes support tickets to one of these teams: "
    f"{', '.join(TEAMS)}. Some routing rules are organization-specific and not obvious. "
    "Write ONE clear, concise instruction (2-5 sentences) that would help a language model route "
    "tickets correctly. Here are a few labeled examples to infer the conventions from:\n{examples}\n"
    "Output only the instruction text, nothing else."
)


def _demo_block(demos: list[Ticket]) -> str:
    if not demos:
        return ""
    lines = [f"Ticket: {d.text}\nTeam: {d.team}" for d in demos]
    return "Examples:\n" + "\n\n".join(lines) + "\n\n"


def _parse_team(text: str) -> str:
    low = text.lower()
    for t in TEAMS:
        if t.lower() in low:
            return t
    return "Success"  # deterministic fallback


def classify(client, instruction: str, demos: list[Ticket], ticket: Ticket) -> str:
    prompt = f"{_demo_block(demos)}Ticket: {ticket.text}\nTeam:"
    reply = client.complete(instruction, prompt)
    return _parse_team(reply.text)


def evaluate(client, instruction: str, demos: list[Ticket], tickets: list[Ticket]) -> tuple[float, int]:
    """Return (accuracy, n_calls)."""
    correct = 0
    for tk in tickets:
        if classify(client, instruction, demos, tk) == tk.team:
            correct += 1
    return correct / len(tickets), len(tickets)


def bootstrap_demos(client, dev: list[Ticket], k: int = 5, n_candidates: int = 5,
                    seed: int = 0) -> tuple[list[Ticket], float, int]:
    """Pick the k-demo subset of dev that scores best on dev. Returns (demos, dev_acc, calls_used)."""
    rng = random.Random(seed)
    best_demos: list[Ticket] = dev[:k]
    best_acc = -1.0
    calls = 0
    for _ in range(n_candidates):
        demos = rng.sample(dev, min(k, len(dev)))
        # score on the dev tickets NOT used as demos, so demos aren't graded on themselves
        held = [t for t in dev if t not in demos] or dev
        acc, c = evaluate(client, BASELINE_INSTRUCTION, demos, held)
        calls += c
        if acc > best_acc:
            best_acc, best_demos = acc, demos
    return best_demos, best_acc, calls


def search_instructions(client, dev: list[Ticket], n: int = 4, seed: int = 0
                        ) -> tuple[str, float, int]:
    """Generate n candidate instructions, score each on dev, keep the best.
    Returns (instruction, dev_acc, calls_used)."""
    rng = random.Random(seed)
    calls = 0
    candidates = [BASELINE_INSTRUCTION]
    for i in range(n):
        examples = "\n".join(f"- {t.text} -> {t.team}" for t in rng.sample(dev, min(6, len(dev))))
        gen = client.complete("You write concise classification instructions.",
                              META_PROMPT.format(examples=examples))
        calls += 1
        text = gen.text.strip()
        if text:
            candidates.append(text)
    best_instr, best_acc = candidates[0], -1.0
    for instr in candidates:
        acc, c = evaluate(client, instr, [], dev)
        calls += c
        if acc > best_acc:
            best_acc, best_instr = acc, instr
    return best_instr, best_acc, calls
