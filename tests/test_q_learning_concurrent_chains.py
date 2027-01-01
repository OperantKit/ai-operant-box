"""Concurrent chains with a Q-learner, ``examples/q_learning_concurrent_chains.py``."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("contingency.schedules.concurrent_chains")
pytest.importorskip("session_analyzer.analytics.delay_reduction")

from contingency.entities import ResponseEvent  # noqa: E402
from contingency.schedules import FI, Concurrent  # noqa: E402
from contingency.schedules.concurrent_chains import ConcurrentChains  # noqa: E402
from session_recorder import read_log  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "q_learning_concurrent_chains.py"


def _load_example():
    spec = importlib.util.spec_from_file_location("q_learning_concurrent_chains", EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


qc = _load_example()


def _fixed_chains() -> ConcurrentChains:
    return ConcurrentChains(
        Concurrent({"left": FI(5.0), "right": FI(100.0)}),
        {"left": FI(3.0), "right": FI(3.0)},
        reinforcer_duration=4.0,
    )


def test_record_marks_the_link_of_every_response(tmp_path: Path) -> None:
    path = tmp_path / "session.txt"
    schedule = qc.RecordedChains(_fixed_chains(), qc.open_log(path, {}))
    responses = {
        1.0: "right",  # initial
        2.0: "left",  # initial, before the entry is set up
        6.0: "left",  # initial: produces the entry
        7.0: "right",  # terminal: the dark key
        8.0: "left",  # terminal, before the reinforcer is set up
        9.0: "left",  # terminal: reinforced
        11.0: "left",  # during the reinforcer
        13.0: "right",  # initial again, on the step at which the food ends
    }
    for t in range(1, 15):
        now = float(t)
        key = responses.get(now)
        schedule.step(now, ResponseEvent(time=now, operandum=key) if key else None)

    body = [
        line.split("\t")
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.startswith("#")
    ]
    assert [(float(r[0]), r[1]) for r in body] == [
        (1.0, "response"),
        (2.0, "response"),
        (6.0, "response"),
        (6.0, "component_change"),
        (7.0, "response"),
        (8.0, "response"),
        (9.0, "response"),
        (9.0, "reinforcer_start"),
        (9.0, "component_change"),
        (11.0, "response"),
        (13.0, "reinforcer_end"),
        (13.0, "component_change"),
        (13.0, "response"),
    ]
    log = read_log(path)
    assert qc.initial_link_responses(log) == (2, 2)
    assert qc.entries(log) == (1, 0)


def test_stimulus_tells_the_links_apart() -> None:
    env = qc.ChainsEnv(lambda seed: _fixed_chains(), max_time=50.0, operanda=("left", "right"))
    obs, _ = env.reset(seed=0)
    seen = [obs["stimulus"]]
    for _ in range(12):
        obs, *_ = env.step(1)
        seen.append(obs["stimulus"])
    assert env.observation_space.contains(obs)
    # Entry at 5 s, food at 8 s for 4 s.
    assert seen[:5] == [qc.INITIAL] * 5
    assert seen[5:8] == [qc.TERMINAL_LEFT] * 3
    assert seen[8:12] == [qc.REINFORCER] * 4
    assert seen[12] == qc.INITIAL


def test_sessions_are_reproducible_and_end_after_the_reinforcers(tmp_path: Path) -> None:
    condition = qc.Condition(20.0, 20.0, 5.0, 15.0)
    runs = [
        qc.run_subject(condition, seed=3, out_dir=tmp_path / name, training=2, recorded=2, food=5)
        for name in ("a", "b")
    ]
    assert [p.name for p in runs[0]] == ["seed03_session03.txt", "seed03_session04.txt"]
    for first, second in zip(*runs, strict=True):
        assert first.read_bytes() == second.read_bytes()
        log = read_log(first)
        assert log.meta.metadata["left_terminal_vi"] == 5.0
        assert sum(type(e).__name__ == "ReinforcerStartEvent" for e in log.events) == 5
        assert sum(type(e).__name__ == "ReinforcerEndEvent" for e in log.events) == 5
        assert sum(qc.entries(log)) == 5
    assert runs[0][0].read_bytes() != runs[0][1].read_bytes()


def test_choice_is_the_mean_of_the_session_proportions(tmp_path: Path) -> None:
    condition = qc.Condition(20.0, 20.0, 5.0, 15.0)
    paths = qc.run_subject(condition, seed=0, out_dir=tmp_path, training=1, recorded=3, food=5)
    result = qc.summarize(condition, paths)
    proportions = []
    for path in paths:
        left, right = qc.initial_link_responses(read_log(path))
        proportions.append(left / (left + right))
    assert result.observed == pytest.approx(sum(proportions) / 3)
    # T = 10 + (5 + 15) / 2 = 20.
    assert result.predicted == pytest.approx(15.0 / 20.0)
    assert result.deviation == pytest.approx(result.observed - 0.75)


def test_a_session_that_runs_out_of_time_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(qc, "MAX_SESSION_SECONDS", 60.0)
    with pytest.raises(RuntimeError, match=r"seed00_session02.txt ended with \d+ of 40"):
        qc.run_subject(qc.Condition(), seed=0, out_dir=tmp_path, training=1, recorded=1, food=40)


@pytest.mark.parametrize(
    ("key", "entry", "food"), [("left", 100.0, 110.0), ("right", 200.0, 250.0)]
)
def test_chains_put_each_interval_on_its_link(
    monkeypatch: pytest.MonkeyPatch, key: str, entry: float, food: float
) -> None:
    # Fixed intervals in place of the variable ones make the times exact.
    monkeypatch.setattr(qc, "VI", lambda interval, seed: FI(interval))
    chains = qc.build_chains(qc.Condition(100.0, 200.0, 10.0, 50.0), seed=0)
    changes = {}
    for t in range(1, 300):
        before = chains.link
        chains.step(float(t), ResponseEvent(time=float(t), operandum=key))
        if chains.link != before:
            changes.setdefault(chains.link, float(t))
    assert changes == {"terminal": entry, "reinforcer": food, "initial": food + 4.0}


def test_equal_links_get_different_interval_sequences() -> None:
    def first_entry(key: str) -> float:
        chains = qc.build_chains(qc.Condition(), seed=0)
        now = 0.0
        while chains.link == "initial":
            now += 1.0
            chains.step(now, ResponseEvent(time=now, operandum=key))
        return now

    assert first_entry("left") != first_entry("right")


def test_state_holds_the_link_the_last_key_the_responses_and_the_time() -> None:
    obs = {
        "stimulus": qc.TERMINAL_RIGHT,
        "last_operandum": 2,
        "responses_since_sr": [1, 3],
        "time_since_sr": [12.0],
    }
    assert qc.state(obs) == (qc.TERMINAL_RIGHT, 2, 1, 3, 2)
    late = {**obs, "responses_since_sr": [90, 90], "time_since_sr": [999.0]}
    assert qc.state(late) == (qc.TERMINAL_RIGHT, 2, 4, 4, 11)


def test_record_of_a_session_that_ends_on_the_right_reinforcer(tmp_path: Path) -> None:
    chains = ConcurrentChains(
        Concurrent({"left": FI(100.0), "right": FI(5.0)}),
        {"left": FI(3.0), "right": FI(3.0)},
        reinforcer_duration=4.0,
    )
    path = tmp_path / "session.txt"
    schedule = qc.RecordedChains(chains, qc.open_log(path, {}))
    for now in (5.0, 8.0):
        schedule.step(now, ResponseEvent(time=now, operandum="right"))
    schedule.close()
    body = [
        line.split("\t")
        for line in path.read_text(encoding="utf-8").splitlines()
        if not line.startswith("#")
    ]
    assert body == [
        ["5.0", "response", "1", "1", "-"],
        ["5.0", "component_change", "initial", "terminal.right"],
        ["8.0", "response", "2", "1", "-"],
        ["8.0", "reinforcer_start", "1", "1.0", "1"],
        ["8.0", "component_change", "terminal.right", "reinforcer"],
        ["12.0", "reinforcer_end", "1", "-"],
        ["12.0", "component_change", "reinforcer", "initial"],
    ]
    assert qc.entries(read_log(path)) == (0, 1)


def test_subjects_differ_in_their_interval_sequences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeds: list[int] = []
    learners: list[int] = []
    build, train = qc.build_chains, qc.train_q
    monkeypatch.setattr(qc, "build_chains", lambda c, s: seeds.append(s) or build(c, s))
    monkeypatch.setattr(
        qc, "train_q", lambda env, **kw: learners.append(kw["seed"]) or train(env, **kw)
    )
    condition = qc.Condition(20.0, 20.0, 5.0, 15.0)
    for seed in (0, 1):
        qc.run_subject(condition, seed=seed, out_dir=tmp_path, training=1, recorded=1, food=2)
    assert len(set(seeds)) == 4
    assert learners == [0, 1]


def test_existing_records_stop_the_run_before_training(tmp_path: Path) -> None:
    (tmp_path / "seed00_session02.txt").write_text("kept")
    with pytest.raises(FileExistsError, match="seed00_session02.txt"):
        qc.run_subject(qc.Condition(), seed=0, out_dir=tmp_path, training=1, recorded=1)
    assert (tmp_path / "seed00_session02.txt").read_text() == "kept"
