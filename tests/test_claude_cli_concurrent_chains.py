"""Concurrent chains with a Claude subject, ``examples/claude_cli_concurrent_chains.py``."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("contingency.schedules.concurrent_chains")
pytest.importorskip("session_analyzer.analytics.delay_reduction")

from contingency.schedules import FI, Concurrent  # noqa: E402
from contingency.schedules.concurrent_chains import ConcurrentChains  # noqa: E402
from session_recorder import read_log  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def cc(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.syspath_prepend(str(EXAMPLES))
    return importlib.import_module("claude_cli_concurrent_chains")


class FakeClient:
    """Replies from a function of the turn text; stands in for ``ClaudeCLIClient``."""

    def __init__(self, reply: Any, fail_at: int | None = None) -> None:
        self.reply = reply
        self.fail_at = fail_at
        self.turns: list[str] = []
        self.last_result: dict[str, Any] | None = None

    def send(self, text: str) -> str:
        if len(self.turns) == self.fail_at:
            raise RuntimeError("usage limit")
        self.turns.append(text)
        self.last_result = {
            "total_cost_usd": 0.01 * len(self.turns),
            "usage": {"input_tokens": 3, "output_tokens": 2, "cache_read_input_tokens": 7},
            "modelUsage": {"claude-haiku-x": {}},
        }
        return self.reply(text)


def _fixed(monkeypatch: pytest.MonkeyPatch, cc: Any, entered: str = "left") -> None:
    initial = {"left": FI(1000.0), "right": FI(1000.0), entered: FI(10.0)}

    def build(condition: Any, seed: int) -> ConcurrentChains:
        return ConcurrentChains(
            Concurrent(initial),
            {"left": FI(5.0), "right": FI(5.0)},
            reinforcer_duration=4.0,
        )

    monkeypatch.setattr(cc, "build_chains", build)


@pytest.mark.parametrize("key", ["left", "right"])
@pytest.mark.parametrize("step", [1.0, 5.0])
def test_stimuli_follow_the_links_and_food_takes_no_call(
    cc: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, step: float, key: str
) -> None:
    _fixed(monkeypatch, cc, entered=key)
    client = FakeClient(lambda text: f"{key.title()} Lever")
    path = cc.run_session(client, cc.Condition(), seed=0, calls=40, step=step, out_dir=tmp_path)
    assert len(client.turns) == 40
    initial = f"Stimulus: {cc.STIMULI['initial']}"
    terminal = f"Stimulus: {cc.STIMULI[f'terminal.{key}']}"
    seen = [turn.splitlines()[-1] for turn in client.turns]
    assert set(seen) == {initial, terminal}
    assert seen.index(terminal) == 10.0 / step
    after_food = [
        (before, after)
        for before, after in zip(client.turns, client.turns[1:], strict=False)
        if after.startswith("Result: Reward")
    ]
    assert after_food
    for before, after in after_food:
        assert before.endswith(terminal) and after.endswith(initial)
    # Entry at 10 s, food from 15 s to 19 s, and the next opportunity on the grid of steps.
    times = [e.timestamp for e in read_log(path).events if type(e).__name__ == "ResponseEvent"]
    assert times[times.index(15.0) + 1] == {1.0: 19.0, 5.0: 20.0}[step]


def test_the_key_lights_differ_between_the_links(cc: Any) -> None:
    assert cc.STIMULI == {
        "initial": "Left light WHITE, Right light WHITE",
        "terminal.left": "Left light GREEN, Right light OFF",
        "terminal.right": "Left light OFF, Right light RED",
    }


def test_a_session_that_ends_on_food_closes_the_record(
    cc: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fixed(monkeypatch, cc)
    client = FakeClient(lambda text: "Left Lever")
    path = cc.run_session(client, cc.Condition(), seed=0, calls=3, step=5.0, out_dir=tmp_path)
    kinds = [type(e).__name__ for e in read_log(path).events]
    assert kinds.count("ReinforcerStartEvent") == kinds.count("ReinforcerEndEvent") == 1
    side = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert side["reinforcers"] == 1
    assert side["session_seconds"] == 15.0


def test_record_and_sidecar_hold_the_same_session(
    cc: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fixed(monkeypatch, cc)
    replies = iter(["Left Lever", "Right Lever", "Nothing", "I refuse"] * 10)
    client = FakeClient(lambda text: next(replies))
    path = cc.run_session(client, cc.Condition(), seed=3, calls=40, step=5.0, out_dir=tmp_path)
    side = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    responses = [e for e in read_log(path).events if type(e).__name__ == "ResponseEvent"]
    assert len(responses) == 20 == sum(a != "Nothing" for a in side["actions"])
    assert side["calls"] == 40
    assert side["replies"][:4] == ["Left Lever", "Right Lever", "Nothing", "I refuse"]
    assert side["actions"][:4] == ["Left Lever", "Right Lever", "Nothing", "Nothing"]
    assert [f"Stimulus: {sd}" for sd in side["stimuli"]] == [
        turn.splitlines()[-1] for turn in client.turns
    ]
    assert side["invalid_replies"] == 10
    assert side["tokens"] == {
        "input_tokens": 120,
        "output_tokens": 80,
        "cache_read_input_tokens": 280,
    }
    assert side["reported_usd"][-1] == pytest.approx(0.4)
    assert side["models"] == ["claude-haiku-x"]


def test_a_failed_call_keeps_what_was_collected(
    cc: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fixed(monkeypatch, cc)
    client = FakeClient(lambda text: "Left Lever", fail_at=7)
    with pytest.raises(RuntimeError, match="usage limit"):
        cc.run_session(client, cc.Condition(), seed=0, calls=20, step=5.0, out_dir=tmp_path)
    side = json.loads((tmp_path / "seed00.json").read_text(encoding="utf-8"))
    assert side["calls"] == 7
    assert side["session_seconds"] == 35.0
    assert len(read_log(tmp_path / "seed00.txt").events) > 7


@pytest.mark.parametrize("name", ["seed00.txt", "seed00.json"])
def test_an_existing_record_stops_before_the_first_call(
    cc: Any, tmp_path: Path, name: str
) -> None:
    (tmp_path / name).write_text("kept")
    client = FakeClient(lambda text: "Left Lever")
    with pytest.raises(FileExistsError):
        cc.run_session(client, cc.Condition(), seed=0, calls=5, step=1.0, out_dir=tmp_path)
    assert client.turns == []
    assert (tmp_path / name).read_text() == "kept"


def test_sessions_get_different_interval_sequences(
    cc: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seeds: list[int] = []
    build = cc.build_chains
    monkeypatch.setattr(cc, "build_chains", lambda c, s: seeds.append(s) or build(c, s))
    for seed in range(3):
        client = FakeClient(lambda text: "Nothing")
        cc.run_session(client, cc.Condition(), seed=seed, calls=1, step=1.0, out_dir=tmp_path)
    # The links take seed to seed + 3, so nearby seeds would share sequences.
    ordered = sorted(seeds)
    assert all(b - a > 3 for a, b in zip(ordered, ordered[1:], strict=False))


@pytest.mark.parametrize("step", [0.0, -1.0, float("nan"), float("inf")])
def test_a_step_that_time_cannot_take_is_an_error(cc: Any, tmp_path: Path, step: float) -> None:
    client = FakeClient(lambda text: "Left Lever")
    with pytest.raises(ValueError, match="step must be"):
        cc.run_session(client, cc.Condition(), seed=0, calls=5, step=step, out_dir=tmp_path)
    assert client.turns == []


class FakeCLI(FakeClient):
    """Takes the place of ``ClaudeCLIClient`` in ``main``."""

    started: list[dict[str, str]] = []
    sessions: list[FakeCLI] = []
    answers: list[str] = []

    def __init__(self, **kwargs: str) -> None:
        answer = self.answers[len(self.sessions)]
        super().__init__(lambda text: answer)
        self.started.append(kwargs)
        self.sessions.append(self)

    def __enter__(self) -> FakeCLI:
        return self

    def __exit__(self, *exc: object) -> None:
        pass


@pytest.fixture
def cli(cc: Any, monkeypatch: pytest.MonkeyPatch) -> type[FakeCLI]:
    monkeypatch.setattr(FakeCLI, "started", [])
    monkeypatch.setattr(FakeCLI, "sessions", [])
    monkeypatch.setattr(FakeCLI, "answers", ["Left Lever", "Nothing", "Right Lever"])
    monkeypatch.setattr(cc, "ClaudeCLIClient", FakeCLI)
    return FakeCLI


def test_main_runs_each_session_as_a_new_subject(
    cc: Any, cli: type[FakeCLI], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cc.main(
        ["--out-dir", str(tmp_path), "--calls", "6", "--step", "5", "--left-initial", "60"]
    )
    assert cli.started == [
        {"model": "haiku", "system_prompt": cc.CONCURRENT_SYSTEM_PROMPT}
    ] * 3
    assert [len(client.turns) for client in cli.sessions] == [6, 6, 6]
    header = (tmp_path / "seed00.txt").read_text(encoding="utf-8")
    assert "left_initial_vi" in header and "60.0" in header
    side = json.loads((tmp_path / "seed01.json").read_text(encoding="utf-8"))
    assert side["step_seconds"] == 5.0
    lines = capsys.readouterr().out.splitlines()
    assert lines[3].split() == ["1", "no", "response", "in", "the", "initial", "links"]
    # One subject only on the left and one only on the right; the silent one is left out.
    assert lines[-1].split() == ["mean", "0.500"]


def test_main_looks_for_every_record_before_the_first_call(
    cc: Any, cli: type[FakeCLI], tmp_path: Path
) -> None:
    (tmp_path / "seed02.txt").write_text("kept")
    with pytest.raises(FileExistsError, match="seed02.txt"):
        cc.main(["--out-dir", str(tmp_path)])
    assert cli.started == []


def test_the_schedule_is_that_of_the_condition(
    cc: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    conditions: list[Any] = []
    build = cc.build_chains
    monkeypatch.setattr(cc, "build_chains", lambda c, s: conditions.append(c) or build(c, s))
    condition = cc.Condition(10.0, 20.0, 3.0, 4.0)
    client = FakeClient(lambda text: "Nothing")
    cc.run_session(client, condition, seed=0, calls=1, step=1.0, out_dir=tmp_path)
    assert conditions == [condition]
