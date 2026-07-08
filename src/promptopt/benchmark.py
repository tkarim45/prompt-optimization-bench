"""Compare four prompting strategies on held-out test accuracy, and report what each cost to build.

- **baseline** — the bare instruction, zero-shot. What you get with no effort.
- **hand-tuned** — a human-written instruction that spells out the org conventions.
- **auto few-shot** — bootstrap-selected demonstrations on top of the bare instruction (no hand
  writing; the examples teach the conventions).
- **instruction search** — model-generated candidate instructions, the best of which is chosen on dev.

Every strategy is scored on the SAME held-out test set. The optimizers spend calls on the dev pool to
build their prompt; that build cost is reported alongside the accuracy so the lift is judged against
what it took to get it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .data import Ticket, split
from .optimize import (BASELINE_INSTRUCTION, HAND_TUNED_INSTRUCTION, bootstrap_demos,
                       evaluate, search_instructions)


@dataclass
class StrategyResult:
    strategy: str
    test_accuracy: float
    dev_accuracy: float | None
    optimization_calls: int          # calls spent building the prompt (on dev)
    test_calls: int
    note: str = ""


def run(client, n_dev: int = 15, k: int = 5, n_candidates: int = 5, n_instructions: int = 4,
        seed: int = 0) -> dict:
    dev, test = split(n_dev=n_dev)
    results: list[StrategyResult] = []

    base_acc, base_calls = evaluate(client, BASELINE_INSTRUCTION, [], test)
    results.append(StrategyResult("baseline", round(base_acc, 3), None, 0, base_calls,
                                  "bare zero-shot instruction"))

    ht_acc, ht_calls = evaluate(client, HAND_TUNED_INSTRUCTION, [], test)
    results.append(StrategyResult("hand_tuned", round(ht_acc, 3), None, 0, ht_calls,
                                  "human-written instruction with the org conventions"))

    demos, demo_dev_acc, boot_calls = bootstrap_demos(client, dev, k=k, n_candidates=n_candidates, seed=seed)
    fs_acc, fs_calls = evaluate(client, BASELINE_INSTRUCTION, demos, test)
    results.append(StrategyResult("auto_few_shot", round(fs_acc, 3), round(demo_dev_acc, 3),
                                  boot_calls, fs_calls, f"bootstrapped {len(demos)} demos on the bare instruction"))

    instr, instr_dev_acc, search_calls = search_instructions(client, dev, n=n_instructions, seed=seed)
    is_acc, is_calls = evaluate(client, instr, [], test)
    results.append(StrategyResult("instruction_search", round(is_acc, 3), round(instr_dev_acc, 3),
                                  search_calls, is_calls, "best of model-generated instructions (on dev)"))

    out = {"n_dev": len(dev), "n_test": len(test),
           "strategies": {r.strategy: asdict(r) for r in results},
           "best_instruction": instr, "chosen_demos": [d.id for d in demos]}
    return out


def format_report(r: dict) -> str:
    header = f"{'strategy':<20} {'test_acc':>9} {'dev_acc':>8} {'opt_calls':>10} {'test_calls':>11}"
    lines = [f"task: support-ticket routing  |  dev {r['n_dev']}  test {r['n_test']}", "", header,
             "-" * len(header)]
    base = r["strategies"]["baseline"]["test_accuracy"]
    for name in ("baseline", "hand_tuned", "auto_few_shot", "instruction_search"):
        s = r["strategies"][name]
        lift = "" if name == "baseline" else f"  ({s['test_accuracy'] - base:+.3f} vs baseline)"
        dev = f"{s['dev_accuracy']:.3f}" if s["dev_accuracy"] is not None else "-"
        lines.append(f"{name:<20} {s['test_accuracy']:>9.3f} {dev:>8} {s['optimization_calls']:>10} "
                     f"{s['test_calls']:>11}{lift}")
    return "\n".join(lines)
