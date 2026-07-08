"""A deterministic offline classifier + instruction generator, for tests and `--offline`.

It routes by generic surface keywords — the same generic intuition a zero-shot model uses — which
makes it imperfect on the org-specific boundary cases (a 'slow dashboard' looks like Infra to it).
It ignores the instruction and demos, so it cannot demonstrate optimization *lift* (that needs a real
instruction-following model); it exists to exercise the run/evaluate/bootstrap/search plumbing with
no network. Real lift numbers come from a Bedrock run.
"""
from __future__ import annotations


class FakeCompleter:
    def complete(self, system: str, prompt: str):
        from .llm import Reply
        if "write" in system.lower() and "instruction" in system.lower():
            return Reply("Route each ticket to the most relevant team based on its main topic.",
                         len(prompt.split()), 12)
        text = prompt.lower()
        # generic keyword routing — deliberately naive about the org conventions
        if any(w in text for w in ("password", "login", "2fa", "sso", "locked", "suspicious")):
            team = "Security"
        elif any(w in text for w in ("invoice", "charge", "refund", "receipt", "plan", "seat", "subscription")):
            team = "Billing"
        elif any(w in text for w in ("dashboard", "report", "export", "metric", "pipeline", "etl", "data")):
            team = "DataPlatform"
        elif any(w in text for w in ("outage", "latency", "server", "cluster", "gateway", "cdn", "deploy", "down")):
            team = "Infra"
        else:
            team = "Success"
        return Reply(team, len(prompt.split()), 2)
