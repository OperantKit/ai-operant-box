"""Initial-link choice of a Claude model in concurrent chains, next to delay reduction.

The procedure, the record and the count of choice are those of
``q_learning_concurrent_chains.py`` (Fantino, 1969): equal initial links, a VI
30-s and a VI 90-s terminal link, and 4 s of food. The subject is a model run
through the ``claude`` CLI (no API key). Each session is a new conversation,
and so a new subject, with its own interval sequences.

    python examples/claude_cli_concurrent_chains.py --step 5 --out-dir runs/chains

One call is one opportunity to respond, and ``--step`` is the session time
between two of them. ``--calls`` ends the session and so limits its cost. At
``--step 1``, the step of the Q-learner, 200 calls cover little more than 200 s
of session, in which few terminal links are entered; a longer step gives more
entries for the same calls, with coarser times.

The stimulus line gives the key lights of the link in force: both white in the
initial links; in a terminal link, green on the left or red on the right, with
the other key dark. The subject is told nothing about the schedules or the
passage of time. There is no call during food.

Each session writes an OKL file and, under the same name, a JSON file with the
replies, the tokens and ``reported_usd``, the running total of the cost that the
CLI reported after each call. Both are kept when a call fails. A session without
a response in the initial links has no choice proportion and is left out of the
mean.

Differences from the article, besides those of the Q-learner example: each
subject has one short session, not daily sessions to a stability criterion.

Needs what ``q_learning_concurrent_chains.py`` needs.

Fantino, E. (1969). Choice and rate of reinforcement. Journal of the
Experimental Analysis of Behavior, 12(5), 723-730.
https://doi.org/10.1901/jeab.1969.12-723
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from q_learning_concurrent_chains import (
    LINKS,
    Condition,
    RecordedChains,
    build_chains,
    initial_link_responses,
    link_in_force,
    open_log,
    summarize,
)
from session_recorder import read_log

from ai_operant_box.agent.api_client import ClaudeCLIClient
from ai_operant_box.agent.llm_agent import StreamingLLMSubject
from ai_operant_box.chamber.concurrent import (
    CONCURRENT_ACTIONS,
    CONCURRENT_SYSTEM_PROMPT,
    ChoiceRecord,
    ConcurrentBox,
)
from ai_operant_box.chamber.environment import VirtualClock

STIMULI = {
    "initial": "Left light WHITE, Right light WHITE",
    "terminal.left": "Left light GREEN, Right light OFF",
    "terminal.right": "Left light OFF, Right light RED",
}
TOKEN_KINDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)


class ChainsBox(ConcurrentBox):
    """``ConcurrentBox`` that shows the link in force and passes over the food."""

    def __init__(self, subject: Any, schedule: RecordedChains) -> None:
        self.time = VirtualClock()
        super().__init__(subject, schedule, clock=self.time)

    def step(self, delta: float = 1.0) -> ChoiceRecord | None:
        # The food can end, and the stimuli change, between two opportunities.
        self.schedule.step(self.time.now + delta)
        while self.schedule.link == "reinforcer":
            self.time.advance(delta)
            self.schedule.step(self.time.now + delta)
        self.current_sd = STIMULI[LINKS[link_in_force(self.schedule)]]
        return super().step(delta)


class MeteredClient:
    """Passes the turns to a client and adds up what each one used."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self.calls = 0
        self.tokens: Counter[str] = Counter()
        self.reported_usd: list[float | None] = []
        self.models: set[str] = set()

    def send(self, text: str) -> str:
        reply = self._client.send(text)
        result = self._client.last_result or {}
        usage = result.get("usage") or {}
        self.calls += 1
        self.tokens.update({kind: usage[kind] for kind in TOKEN_KINDS if usage.get(kind)})
        self.reported_usd.append(result.get("total_cost_usd"))
        self.models.update(result.get("modelUsage") or {})
        return str(reply)


def new_record(out_dir: Path, seed: int) -> Path:
    """The OKL file of a session. An earlier record there is an error."""
    path = out_dir / f"seed{seed:02d}.txt"
    for file in (path, path.with_suffix(".json")):
        if file.exists():
            raise FileExistsError(f"{file} already exists")
    return path


def run_session(
    client: Any, condition: Condition, *, seed: int, calls: int, step: float, out_dir: Path
) -> Path:
    """Run one session of ``calls`` opportunities to respond. Returns the OKL file."""
    if not (math.isfinite(step) and step > 0):
        raise ValueError(f"step must be finite and > 0, got {step!r}")
    path = new_record(out_dir, seed)
    metered = MeteredClient(client)
    subject = StreamingLLMSubject(metered, actions=CONCURRENT_ACTIONS)
    # build_chains takes four consecutive seeds, so 0, 1, 2 would share sequences.
    own_seed = int(np.random.SeedSequence(seed).generate_state(1)[0])
    intervals = {f"{name}_vi": value for name, value in asdict(condition).items()}
    metadata = {**intervals, "subject": "Claude model", "seed": seed, "step_seconds": step}
    record = RecordedChains(build_chains(condition, own_seed), open_log(path, metadata))
    box = ChainsBox(subject, record)
    seconds = 0.0
    try:
        for _ in range(calls):
            box.step(step)
            seconds = box.time.now
    finally:
        record.close()
        sidecar = {
            "calls": metered.calls,
            "step_seconds": step,
            "session_seconds": seconds,
            "reinforcers": record.reinforcers,
            "invalid_replies": subject.invalid_count,
            "models": sorted(metered.models),
            "tokens": dict(metered.tokens),
            "reported_usd": metered.reported_usd,
            "stimuli": [h["sd"] for h in subject.history],
            "actions": [h["r"] for h in subject.history],
            "replies": [h["raw"] for h in subject.history],
        }
        path.with_suffix(".json").write_text(
            json.dumps(sidecar, indent=1, ensure_ascii=False), encoding="utf-8"
        )
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default="haiku")
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument("--calls", type=int, default=200, help="per session")
    parser.add_argument("--step", type=float, default=1.0, help="seconds between two calls")
    for name, value in asdict(Condition()).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=float, default=value)
    args = parser.parse_args(argv)
    condition = Condition(**{name: getattr(args, name) for name in asdict(Condition())})

    for seed in range(args.sessions):
        new_record(args.out_dir, seed)

    print(condition)
    print("seed  observed  predicted  deviation  initial L/R  entries L/R  food")
    observed = []
    for seed in range(args.sessions):
        with ClaudeCLIClient(model=args.model, system_prompt=CONCURRENT_SYSTEM_PROMPT) as client:
            path = run_session(
                client,
                condition,
                seed=seed,
                calls=args.calls,
                step=args.step,
                out_dir=args.out_dir,
            )
        left, right = initial_link_responses(read_log(path))
        if left + right == 0:
            print(f"{seed:4d}  no response in the initial links", flush=True)
            continue
        choice = summarize(condition, [path])
        food = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["reinforcers"]
        observed.append(choice.observed)
        print(
            f"{seed:4d}  {choice.observed:8.3f}  {choice.predicted:9.3f}  "
            f"{choice.deviation:+9.3f}  {left:5d}/{right:<5d}  "
            f"{choice.entries[0]:5d}/{choice.entries[1]:<5d}  {food:4d}",
            flush=True,
        )
    if observed:
        print(f"mean  {fmean(observed):8.3f}")


if __name__ == "__main__":
    main()
