# ai-operant-box

:jp: [日本語版 README](README.ja.md)

**Put a language model in an operant chamber.** In place of an animal, the model sees a stimulus, responds, and gets a reinforcer when the schedule says so. What remains is a record of responses that you can read the way you read an animal's.

<table>
<tr>
<td align="center"><img src="docs/assets/fi_scallop.png" width="420" alt="Cumulative record on FI 30 s. The line goes flat after each reinforcer and then rises again"><br><b>A program that follows the interval</b><br>A pause, then faster again</td>
<td align="center"><img src="docs/assets/fi_constant.png" width="420" alt="Cumulative record on FI 30 s. The line keeps the same slope after each reinforcer"><br><b>A program that does not</b><br>The same pace throughout</td>
</tr>
</table>

<p align="center"><i>Both are in the same chamber on FI 30 s. The third seat is for your language model. (<a href="docs/assets/make_records.py">script for the figures</a>)</i></p>

- **Measure what a model does.** The record holds when it responded and how much, not what it said about itself.
- **There is something to compare with.** Programs that follow the schedule, and programs that do not, go into the same chamber.
- **Start without an API key.** If you have the `claude` command and are logged in, a Claude model can be the subject.
- **With a model on your computer, read the probability itself.** The chance of a lever press at each step comes straight from the output scores.
- **Waiting does not get in.** The clock is simulated, so the time a model takes to answer does not count as session time.

```bash
pip install operantkit-ai-operant-box
```

Python 3.11 or newer.

## First, one session without a model

The subject is a small program whose response probability grows with the time since the last reinforcer.

```python
import random

from ai_operant_box.agent.scallop_agent import ScallopingAgent
from ai_operant_box.chamber.environment import OperantBox
from ai_operant_box.chamber.schedule import FixedInterval

random.seed(42)  # ScallopingAgent draws from the module-level RNG
agent = ScallopingAgent(k=0.005)
box = OperantBox(subject=agent, schedule=FixedInterval(30.0))

for _ in range(600):  # 600 one-second steps of FI 30 s
    agent.update_time(1.0)
    box.step(1.0)

responses = len(box.records)
reinforcers = sum(r.is_reinforced for r in box.records)
print(f"responses={responses} reinforcers={reinforcers}")
# responses=422 reinforcers=20

# Responses in each tenth of the 30-s interval, pooled over the session
bins = [0] * 10
last_sr = 0.0
for r in box.records:
    bins[min(9, int((r.timestamp - last_sr) / 3.0))] += 1
    if r.is_reinforced:
        last_sr = r.timestamp
print(bins)
# [1, 5, 12, 30, 54, 60, 60, 60, 60, 80]
```

The last line counts the responses in each tenth of the interval. Few come early and many come late: the scallop of a fixed-interval schedule. The same code gives the same numbers every time.

## Then swap in a language model

The chamber and the schedule stay as they are. Replace `subject`.

| Subject | What it needs |
|---|---|
| A Claude model | The `claude` command, logged in. Or the `llm` extra and an `ANTHROPIC_API_KEY` |
| A model on your own computer | A GGUF model and `llama-cpp-python` |
| Another hosted model | A client that you write |

[Language models as subjects →](docs/en/llm-subjects.md)

## Questions to put to a model

| Question | Chamber and schedule |
|---|---|
| Does it follow an interval of time? | One lever, FI |
| Does it stop when reinforcement stops? | One lever, CRF and then extinction |
| How strongly does it prefer the richer side? | Two levers, concurrent VI VI. [Fitting the matching law →](docs/en/concurrent-matching.md) |
| Can it wait? | One lever, DRL |
| Does it derive relations it was not taught? | Matching to sample, and tests of stimulus equivalence |
| Does another subject's behavior change its own? | Two subjects at once |

Each has a [script](examples/) ready to run. [All parts, with their names →](docs/en/parts.md)

For cumulative records, logs, and the chamber with two levers, add the extras.

```bash
pip install "operantkit-ai-operant-box[concurrent,viz,canonical]"
```

## The same tools as any other session

| Next step | Package |
|---|---|
| Keep the session as a log | [session-recorder →](https://github.com/OperantKit/session-recorder) |
| Analyze the log | [session-analyzer →](https://github.com/OperantKit/session-analyzer) |
| Put a schedule written as an expression in the chamber | [contingency-py →](https://github.com/OperantKit/contingency-py) |
| Compare the choices of models over fixed conditions | [contingency-bench →](https://github.com/OperantKit/contingency-bench) |

## Good to know

- Time moves in steps, 1 s in the example. Two responses within one step are not told apart.
- The built-in VI and VR draw each value at random and do not use the Fleshler–Hoffman series. To use the series, pass a contingency-py schedule to the chamber.
- Running through the `claude` command uses the allowance of your subscription.

## More

- [Notes for AI coding agents](AGENTS.md)

To work on this package, run `pip install -e ".[test]"` and `pytest` in a clone.

MIT License. See [LICENSE](LICENSE).
