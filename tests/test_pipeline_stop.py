"""Stopping a running step: what is found, what is sent, and what is recorded."""

import os
import signal
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from typer.testing import CliRunner

from conftest import CUBE_CITY
from shade_pipeline.cli import app
from shade_pipeline.runner import ChainOptions, ChainStopped, run_chain
from shade_pipeline.runstate import RunState, StepStatus
from shade_pipeline.stop import RunningStep, find_running, stop_step


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    cities = tmp_path / "cities"
    cities.mkdir()
    (cities / "cube.yaml").write_text(
        yaml.safe_dump(CUBE_CITY.model_dump(mode="json", exclude_none=True)), encoding="utf-8"
    )
    return tmp_path


def _state(workspace: Path) -> RunState:
    return RunState.open("cube", cities_dir=workspace / "cities", data_root=workspace / "data")


def test_only_a_step_with_a_live_process_is_found(workspace: Path) -> None:
    """A record that says running with nothing behind it is failed already."""
    state = _state(workspace)
    assert find_running(state) is None

    log, events = state.paths_for("tiles")
    state.begin("tiles", log=log, events=events)  # pid = this process, alive
    found = find_running(state)
    assert found == RunningStep("tiles", os.getpid())

    # The same record with a pid nobody answers to: nothing to stop.
    dead = _state(workspace)
    record = dead.record("tiles")
    object.__setattr__(record, "pid", 0x7FFFFFFF)
    object.__setattr__(record, "pid_started_at", None)
    assert find_running(dead) is None


def test_stop_asks_first_and_kills_the_group_on_request() -> None:
    sent: list[tuple[str, int, int]] = []
    running = RunningStep("tiles", 4242)

    with (
        patch("shade_pipeline.stop.os.kill", lambda pid, sig: sent.append(("kill", pid, sig))),
        patch(
            "shade_pipeline.stop.os.killpg", lambda pgid, sig: sent.append(("killpg", pgid, sig))
        ),
        patch("shade_pipeline.stop.os.getpgid", lambda pid: pid),
    ):
        polite = stop_step(running)
        hard = stop_step(running, kill=True)

    assert sent == [("kill", 4242, signal.SIGTERM), ("killpg", 4242, signal.SIGKILL)]
    assert "SIGTERM" in polite and "tiles" in polite
    assert "SIGKILL" in hard and "process group" in hard


def test_a_sigterm_records_the_step_as_stopped_and_ends_the_chain(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What `shade-engine run` does with the signal, minus the signal.

    The handler raises ChainStopped from wherever the main thread is; here it
    is raised from inside a step, which is where it lands in step_scope and is
    written down with its sentence. And it is never "optional, carrying on",
    even for a step that is.
    """

    def stopped_midway(*_args: object, **_kwargs: object) -> object:
        raise ChainStopped

    monkeypatch.setattr("shade_pipeline.runner.write_cadastre_layer", stopped_midway)
    monkeypatch.setattr("shade_pipeline.runner._require_artifacts", lambda *_args: None)
    options = ChainOptions(
        cities_dir=workspace / "cities",
        output_root=workspace / "out",
        data_root=workspace / "data",
        footprints=False,
        tree_inventory=False,
    )

    with pytest.raises(ChainStopped, match="stopped by the operator"):
        run_chain(
            "cube",
            steps=("cadastre", "tiles"),
            options=options,
            source=lambda *_a: None,  # type: ignore[arg-type]
        )

    state = _state(workspace)
    assert state.status("cadastre") is StepStatus.FAILED
    assert "stopped by the operator" in (state.record("cadastre").error or "")
    assert state.status("tiles") is StepStatus.PENDING, "a stop is not a carry-on"


def test_the_stop_command_names_what_it_sent(workspace: Path) -> None:
    state = _state(workspace)
    log, events = state.paths_for("build")
    state.begin("build", log=log, events=events)
    sent: list[tuple[int, int]] = []

    with patch("shade_pipeline.stop.os.kill", lambda pid, sig: sent.append((pid, sig))):
        result = CliRunner().invoke(
            app,
            [
                "stop",
                "cube",
                "--cities-dir",
                str(workspace / "cities"),
                "--data-root",
                str(workspace / "data"),
            ],
        )

    assert result.exit_code == 0, result.output
    assert f"SIGTERM to pid {os.getpid()} (build)" in result.output
    assert sent == [(os.getpid(), signal.SIGTERM)]


def test_the_stop_command_says_when_nothing_runs(workspace: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "stop",
            "cube",
            "--cities-dir",
            str(workspace / "cities"),
            "--data-root",
            str(workspace / "data"),
        ],
    )

    assert result.exit_code == 1
    assert "nothing is running" in result.output
