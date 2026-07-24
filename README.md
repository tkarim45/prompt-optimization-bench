# prompt-optimization-bench

**Do automatically-optimized prompts actually beat a bare or hand-written one, and which method
earns its cost?** This benchmarks two auto-optimizers (DSPy-style bootstrap few-shot, APE/OPRO-style
instruction search) against a bare zero-shot prompt and a human-written one, on held-out accuracy, for
a task with an *org-specific* labeling convention.

```bash
pip install -e ".[dev,real]"
prompt-optimization-bench                  # real Claude on Bedrock
prompt-optimization-bench --k 5 --n-instructions 4 --json results.json
prompt-optimization-bench --offline        # deterministic keyword fake, no keys
pytest -q                                  # offline tests — no keys, no network
```


## Architecture

![architecture](docs/assets/architecture.png)

*Interactive/exportable version: [`docs/assets/architecture.html`](docs/assets/architecture.html).*

## Why this task

Prompt optimization can only show a real, attributable lift when the task has a rule the model can't
guess from general knowledge but *can* learn from examples or a good instruction. So the task is
routing support tickets to five internal teams where several conventions cut against the obvious
surface reading, a *slow dashboard* goes to DataPlatform, not Infra; a *login failure after a deploy*
goes to Security, not Infra; *export my invoices* is Billing, not DataPlatform. Gold labels are
objective (defined by the conventions), so the accuracy delta measures the *prompt*, not label noise.
The optimizers may only touch a 15-ticket dev pool; every strategy is scored on the same 33 held-out
test tickets.

## Results (real run: Claude Haiku 4.5 on Bedrock, dev 15 / test 33)

| strategy | test accuracy | dev accuracy | build calls | lift vs baseline |
|---|---:|---:|---:|---:|
| baseline (bare zero-shot) | 0.909 |, | 0 |, |
| hand-tuned (human instruction w/ conventions) | **0.970** |, | 0 | **+0.061** |
| auto few-shot (bootstrapped demos) | 0.909 | 1.000 | 50 | **+0.000** |
| instruction search (best generated instruction) | **0.970** | 0.933 | 79 | **+0.061** |

## Findings

- **Automatic *instruction* search matched the human expert prompt, without a human writing the
  rules.** Instruction search generated candidate instructions, scored them on dev, and picked one that
  hit **0.970 on test (+6 points over baseline)**, exactly tying the hand-written instruction that
  spelled out the org conventions. The automation recovered expert knowledge from 15 labeled examples,
  at a cost of ~79 dev calls. This is the case for prompt optimization: it can reach hand-tuned quality
  with no hand-tuning.
- **Automatic *few-shot* bootstrapping was a trap here, perfect on dev, zero lift on test.** The
  bootstrap optimizer found a demo set scoring **1.000 on dev** and **0.909 on test, identical to the
  bare baseline**. It optimized itself straight into overfitting: with a small dev pool, "pick the demos
  that score best on dev" selects for dev quirks, not generalizable signal. A demo set that looks
  perfect in validation can do nothing in production. Reporting dev accuracy next to test accuracy is
  what exposes it.
- **The two auto-optimizers disagreed, and only one worked, the lift was in the instruction, not the
  examples.** Same task, same budget, same model: instruction search +6 points, few-shot bootstrap +0.
  "Prompt optimization" is not one thing; *which* part of the prompt you optimize decides whether it
  helps. Here the org conventions were better captured as an explicit instruction than inferred from a
  handful of demos.
- **The baseline was already strong (0.909), which is the honest context.** A capable model gets the
  intuitive majority of tickets right zero-shot; optimization only moves the convention-dependent
  boundary cases. The ceiling for *any* prompt method on this task was small, and only instruction-
  level optimization captured it.

**The takeaway:** auto prompt optimization is real but not automatic magic. Instruction search bought
hand-tuned quality for free; few-shot bootstrapping bought a validation illusion. The discipline that
separates them is a held-out test set and reporting dev-vs-test side by side, without it, the
overfit few-shot result would have looked like a 1.000 win.

> ⚠️ Scope: one task, one model, 15 dev / 33 test, and a baseline already at 0.909 so headroom is
> small. The exact deltas are directional, a harder task with more headroom would widen them. But the
> two structural findings (instruction search ≈ hand-tuned; bootstrap few-shot overfits a small dev
> pool to zero test lift) are the reproducible results and match the known behavior of these methods.

## How it works

```
src/promptopt/
  data.py        48 support tickets with an org-specific routing convention; fixed dev/test split
  llm.py         Claude client (Bedrock default / direct Anthropic)
  optimize.py    classify · evaluate · bootstrap_demos (DSPy-style) · search_instructions (APE-style)
  benchmark.py   score baseline / hand-tuned / auto-few-shot / instruction-search on held-out test
  fake.py        deterministic keyword classifier for offline tests
  cli.py         run real (Bedrock/Anthropic) or --offline, optional --json
```

Both optimizers spend their calls only on the dev pool; the report shows that build cost next to the
test accuracy, so a method's lift is judged against what it took to get it. The offline path uses a
keyword fake (which ignores the prompt, so it can't show lift) purely to exercise the
evaluate/bootstrap/search plumbing in CI without keys.

## License

MIT
