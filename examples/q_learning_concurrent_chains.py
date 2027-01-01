"""Initial-link choice of a Q-learner in concurrent chains, next to delay reduction.

The subject is the tabular Q-learner of contingency-py
(``contingency.envs.tabular``) with its default parameters. The procedure is
the concurrent chains of Fantino (1969): equal initial links, a VI 30-s and a
VI 90-s terminal link, 4 s of food, and sessions of 40 reinforcers. Each seed
is one subject, with its own interval sequences, that runs 28 sessions; the
last 4 are recorded, one OKL file per session. Choice is the proportion of
initial-link responses made on the left key, averaged over the recorded
sessions; session-analyzer gives the prediction.

    python examples/q_learning_concurrent_chains.py --out-dir runs/delay-reduction

Besides the state of a concurrent schedule (the last key, the responses on
each key and the time since the reinforcer), the subject observes which link
is in force, as the key lights show it to a pigeon. It goes on learning and
exploring in the recorded sessions: one action in ten is drawn at random from
left, right and no response. The greedy policy of a fixed table is not used,
because it can repeat one action forever in a state that no longer changes, such
as pecking the dark key in a terminal link.

In a record, ``component_change`` marks the links (``initial``,
``terminal.left``, ``terminal.right``, ``reinforcer``). The response that
produces an entry or a reinforcer comes before the change at the same time, so
every response belongs to the link in force before it.

Differences from the article: the VI intervals have the same means but not the
same values, time moves in steps of 1 s with at most one response in each, the
number of sessions is fixed instead of a stability criterion, and the left key
always leads to the shorter terminal link.

Needs a contingency-py that provides ``contingency.schedules.concurrent_chains``,
with its ``gym`` extra, a session-analyzer that provides
``analytics.delay_reduction``, and session-recorder.

Fantino, E. (1969). Choice and rate of reinforcement. Journal of the
Experimental Analysis of Behavior, 12(5), 723-730.
https://doi.org/10.1901/jeab.1969.12-723
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from contingency.entities import Outcome
from contingency.entities import ResponseEvent as KeyPeck
from contingency.envs import ScheduleEnv
from contingency.envs.tabular import train_q
from contingency.schedules import VI, Concurrent
from contingency.schedules.concurrent_chains import ConcurrentChains
from gymnasium import spaces
from session_analyzer.analytics.delay_reduction import predict_delay_reduction_choice
from session_recorder import (
    ComponentChangeEvent,
    OklSink,
    ReinforcerEndEvent,
    ReinforcerStartEvent,
    ResponseEvent,
    read_log,
)

KEYS = ("left", "right")
FOOD_SECONDS = 4.0
# A session ends after the reinforcers; this only stops one that never would.
MAX_SESSION_SECONDS = 50_000.0

INITIAL, TERMINAL_LEFT, TERMINAL_RIGHT, REINFORCER = range(4)
LINKS = ("initial", "terminal.left", "terminal.right", "reinforcer")

CAP, TIME_BIN, N_TIME_BINS = 4, 5.0, 12
N_STATES = (len(LINKS), len(KEYS) + 1, CAP + 1, CAP + 1, N_TIME_BINS)


@dataclass(frozen=True)
class Condition:
    """Mean intervals (s) of the four links, all VI."""

    left_initial: float = 120.0
    right_initial: float = 120.0
    left_terminal: float = 30.0
    right_terminal: float = 90.0


@dataclass(frozen=True)
class Choice:
    """Choice of one subject over its recorded sessions."""

    session_proportions: tuple[float, ...]
    observed: float
    predicted: float
    deviation: float
    entries: tuple[int, int]


def build_chains(condition: Condition, seed: int) -> ConcurrentChains:
    """The procedure, with a different interval sequence in each link."""
    return ConcurrentChains(
        Concurrent(
            {
                "left": VI(condition.left_initial, seed=seed),
                "right": VI(condition.right_initial, seed=seed + 1),
            }
        ),
        {
            "left": VI(condition.left_terminal, seed=seed + 2),
            "right": VI(condition.right_terminal, seed=seed + 3),
        },
        reinforcer_duration=FOOD_SECONDS,
    )


def link_in_force(schedule: Any) -> int:
    """Index into ``LINKS`` of what is in force after the last step."""
    if schedule.link == "terminal":
        return TERMINAL_LEFT if schedule.operandum == "left" else TERMINAL_RIGHT
    return INITIAL if schedule.link == "initial" else REINFORCER


class RecordedChains:
    """A ``ConcurrentChains`` that writes every step to an OKL sink."""

    def __init__(self, schedule: ConcurrentChains, sink: OklSink) -> None:
        self._schedule = schedule
        self._sink = sink
        self._link = INITIAL
        self._responses = 0
        self._reinforcers = 0
        self._food_end = 0.0

    @property
    def components(self) -> dict[str, Any]:
        return self._schedule.components

    @property
    def reinforcers(self) -> int:
        """Reinforcers delivered so far."""
        return self._reinforcers

    @property
    def link(self) -> str:
        return self._schedule.link

    @property
    def operandum(self) -> str | None:
        return self._schedule.operandum

    def step(self, now: float, event: KeyPeck | None = None) -> Outcome:
        outcome = self._schedule.step(now, event)
        if self._link == REINFORCER and outcome.meta["link"] != "reinforcer":
            # The schedule ends the food within a rounding error of its time.
            self._end_food(min(self._food_end, now))
        if event is not None:
            self._responses += 1
            self._sink.emit(
                ResponseEvent(
                    id=self._responses, timestamp=now, operandum=KEYS.index(event.operandum)
                )
            )
        if outcome.reinforced:
            self._reinforcers += 1
            self._food_end = now + self._schedule.reinforcer_duration
            self._sink.emit(
                ReinforcerStartEvent(
                    id=self._reinforcers,
                    timestamp=now,
                    operandum=KEYS.index(outcome.meta["operandum"]),
                )
            )
        self._change_to(link_in_force(self._schedule), now)
        return outcome

    def close(self) -> None:
        """Write the end of a reinforcer that the session ended on."""
        if self._link == REINFORCER:
            self._end_food(self._food_end)

    def reset(self) -> None:
        raise RuntimeError("one record holds one session; build a new RecordedChains")

    def _end_food(self, at: float) -> None:
        self._sink.emit(ReinforcerEndEvent(id=self._reinforcers, timestamp=at))
        self._change_to(INITIAL, at)

    def _change_to(self, link: int, at: float) -> None:
        if link != self._link:
            self._sink.emit(ComponentChangeEvent(LINKS[self._link], LINKS[link], at))
            self._link = link


class ChainsEnv(ScheduleEnv):
    """``ScheduleEnv`` whose observation also has the link in force (``stimulus``)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        assert isinstance(self.observation_space, spaces.Dict)
        self.observation_space = spaces.Dict(
            {**self.observation_space.spaces, "stimulus": spaces.Discrete(len(LINKS))}
        )

    def _observation(self) -> dict[str, Any]:
        return {**super()._observation(), "stimulus": link_in_force(self._schedule)}


def state(obs: dict[str, Any]) -> tuple[int, ...]:
    """Link, last key, responses per key (capped) and time since the reinforcer (binned)."""
    left, right = obs["responses_since_sr"]
    time = int(float(obs["time_since_sr"][0]) // TIME_BIN)
    return (
        int(obs["stimulus"]),
        int(obs["last_operandum"]),
        min(int(left), CAP),
        min(int(right), CAP),
        min(time, N_TIME_BINS - 1),
    )


def open_log(path: Path, metadata: dict[str, Any]) -> OklSink:
    sink = OklSink(path)
    sink.write_header(
        session_name=path.stem,
        clock_type="VirtualClock",
        session_start=0.0,
        metadata={"operandum_labels": "0=left, 1=right", **metadata},
    )
    return sink


def run_subject(
    condition: Condition,
    *,
    seed: int,
    out_dir: Path,
    training: int = 24,
    recorded: int = 4,
    food: int = 40,
) -> list[Path]:
    """Run one subject, recording its last sessions. Returns the OKL files.

    Raises ``FileExistsError`` before the first session if a record is already
    there, and ``RuntimeError`` if a recorded session ran out of time before
    its last reinforcer.
    """
    if training < 0 or recorded < 1:
        raise ValueError("training must be >= 0 and recorded >= 1")
    paths = [
        out_dir / f"seed{seed:02d}_session{session:02d}.txt"
        for session in range(training + 1, training + recorded + 1)
    ]
    for path in paths:
        if path.exists():
            raise FileExistsError(f"{path} already exists")
    intervals = {f"{name}_vi": value for name, value in asdict(condition).items()}
    records: list[RecordedChains] = []
    started = 0

    def next_session(schedule_seed: int) -> Any:
        # train_q resets the environment, and so calls this, once per session.
        nonlocal started
        started += 1
        # Its seeds are those of the sessions, the same for every subject.
        own_seed = np.random.SeedSequence([seed, schedule_seed]).generate_state(1)[0]
        chains = build_chains(condition, int(own_seed))
        if started <= training:
            return chains
        path = paths[started - training - 1]
        sink = open_log(path, {**intervals, "subject": "tabular Q-learner", "seed": seed})
        records.append(RecordedChains(chains, sink))
        return records[-1]

    env = ChainsEnv(next_session, max_time=MAX_SESSION_SECONDS, operanda=KEYS, max_reinforcers=food)
    train_q(env, episodes=training + recorded, seed=seed, state=state, n_states=N_STATES)
    for path, record in zip(paths, records, strict=True):
        record.close()
        if record.reinforcers != food:
            raise RuntimeError(f"{path.name} ended with {record.reinforcers} of {food} reinforcers")
    return paths


def initial_link_responses(log: Any) -> tuple[int, int]:
    """Responses on the left and the right key during the initial links."""
    responses: list[int | None] = []
    link = LINKS[INITIAL]
    for event in log.events:
        if isinstance(event, ComponentChangeEvent):
            link = event.to_component
        elif isinstance(event, ResponseEvent) and link == LINKS[INITIAL]:
            responses.append(event.operandum)
    return responses.count(KEYS.index("left")), responses.count(KEYS.index("right"))


def entries(log: Any) -> tuple[int, int]:
    """Entries to the left and the right terminal link."""
    changes = [e.to_component for e in log.events if isinstance(e, ComponentChangeEvent)]
    return changes.count(LINKS[TERMINAL_LEFT]), changes.count(LINKS[TERMINAL_RIGHT])


def summarize(condition: Condition, paths: list[Path]) -> Choice:
    """Choice over the recorded sessions of one subject, read back from the files."""
    sessions = []
    entered = [0, 0]
    for path in paths:
        log = read_log(path)
        left, right = initial_link_responses(log)
        prediction = predict_delay_reduction_choice(
            **asdict(condition), left_responses=left, right_responses=right
        )
        if prediction.observed_proportion_left is None:
            raise ValueError(f"{path} has no initial-link responses")
        sessions.append(prediction.observed_proportion_left)
        for side, n in enumerate(entries(log)):
            entered[side] += n
    observed = fmean(sessions)
    return Choice(
        session_proportions=tuple(sessions),
        observed=observed,
        predicted=prediction.predicted_proportion_left,
        deviation=observed - prediction.predicted_proportion_left,
        entries=(entered[0], entered[1]),
    )


def main() -> None:
    defaults = Condition()
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument(
        "--training", type=int, default=24, help="sessions before the recorded ones"
    )
    parser.add_argument("--recorded", type=int, default=4, help="recorded sessions")
    parser.add_argument("--reinforcers", type=int, default=40, help="per session")
    for name, value in asdict(defaults).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=float, default=value)
    args = parser.parse_args()
    condition = Condition(**{name: getattr(args, name) for name in asdict(defaults)})

    print(condition)
    print("seed  observed  predicted  deviation  entries L/R  sessions")
    observed = []
    for seed in range(args.seeds):
        paths = run_subject(
            condition,
            seed=seed,
            out_dir=args.out_dir,
            training=args.training,
            recorded=args.recorded,
            food=args.reinforcers,
        )
        choice = summarize(condition, paths)
        observed.append(choice.observed)
        print(
            f"{seed:4d}  {choice.observed:8.3f}  {choice.predicted:9.3f}  "
            f"{choice.deviation:+9.3f}  {choice.entries[0]:5d}/{choice.entries[1]:<5d}  "
            + " ".join(f"{p:.3f}" for p in choice.session_proportions),
            flush=True,
        )
    print(f"mean  {fmean(observed):8.3f}")


if __name__ == "__main__":
    main()
