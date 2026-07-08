"""Offline tests — deterministic keyword fake, no keys, no network.

They verify the task data is well-formed and that the optimization plumbing (evaluate / bootstrap /
search / full run) produces correct shapes and honors its call budgets. The keyword fake ignores the
instruction and demos, so it can't show optimization *lift* — that's what the real Bedrock run in the
README measures.
"""
from __future__ import annotations

from promptopt.benchmark import run
from promptopt.data import TEAMS, TICKETS, split
from promptopt.fake import FakeCompleter
from promptopt.optimize import BASELINE_INSTRUCTION, bootstrap_demos, evaluate, search_instructions


def test_task_data_wellformed():
    ids = [t.id for t in TICKETS]
    assert len(ids) == len(set(ids))
    for t in TICKETS:
        assert t.team in TEAMS
        assert t.text
    # every team appears at least twice so the task isn't degenerate
    for team in TEAMS:
        assert sum(1 for t in TICKETS if t.team == team) >= 2


def test_split_is_disjoint():
    dev, test = split(n_dev=15)
    assert len(dev) == 15
    assert set(t.id for t in dev).isdisjoint(t.id for t in test)


def test_evaluate_returns_accuracy_and_callcount():
    _, test = split()
    acc, calls = evaluate(FakeCompleter(), BASELINE_INSTRUCTION, [], test)
    assert 0.0 <= acc <= 1.0
    assert calls == len(test)


def test_bootstrap_returns_k_demos_and_counts_calls():
    dev, _ = split()
    demos, dev_acc, calls = bootstrap_demos(FakeCompleter(), dev, k=5, n_candidates=4, seed=1)
    assert len(demos) == 5
    assert 0.0 <= dev_acc <= 1.0
    assert calls > 0                                   # spent dev evaluations


def test_search_returns_instruction():
    dev, _ = split()
    instr, dev_acc, calls = search_instructions(FakeCompleter(), dev, n=3, seed=1)
    assert isinstance(instr, str) and instr
    assert 0.0 <= dev_acc <= 1.0
    assert calls > 0


def test_full_run_shapes():
    r = run(FakeCompleter(), n_dev=15, k=5, n_candidates=3, n_instructions=2)
    assert set(r["strategies"]) == {"baseline", "hand_tuned", "auto_few_shot", "instruction_search"}
    for s in r["strategies"].values():
        assert 0.0 <= s["test_accuracy"] <= 1.0
    assert len(r["chosen_demos"]) == 5
