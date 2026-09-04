"""Stopping a step that is running: the one act the console could not do.

On 2026-09-04 a ``tiles`` step sat twenty minutes in a silent network tail and
the only way to stop it was ``kill <pid>`` from another terminal. What the
state file knows -- the pid and the instant it started, since fase 12.1 -- is
all this needs; what it adds is the sentence that goes with the signal.

Two strengths, on purpose. ``SIGTERM`` to the supervisor is the polite one:
``shade-engine run`` turns it into :class:`shade_pipeline.runner.ChainStopped`,
the step is recorded as failed with "stopped by the operator", and the worker
pools finish the units in flight before letting go -- up to a few minutes for a
tile unit, which is the price of never leaving a half-written archive that
``resume`` might trust (it would not: archives are renamed into place, but the
wait is still the honest end). ``SIGKILL`` to the whole process group is the
other one, for when the polite one is not answered; the supervisor is a session
leader (``start_new_session=True`` wherever it is launched), so its group id is
its pid and one signal reaches the pool. A killed supervisor writes nothing,
and the state reads it as failed with no reason, which is exactly what it is.

Kept out of ``runstate`` -- that module describes, this one acts -- and out of
the console, so ``shade-engine stop`` can do the same thing from a terminal.
"""

import os
import signal
from dataclasses import dataclass

from shade_pipeline.runstate import LOG_STEPS, RunState, StepRecord, StepStatus

STOPPED_BY_OPERATOR: str = "stopped by the operator"
"""The reason a stopped step records, verbatim, so a reader can grep for it."""


@dataclass(frozen=True)
class RunningStep:
    """A step whose process is alive right now, and the pid that is it."""

    step: str
    pid: int


def find_running(state: RunState) -> RunningStep | None:
    """The step of this city that is running *and* whose process still exists.

    ``is_alive`` and not "the record says running": what happens next is a
    signal, and a recycled pid belongs to somebody else's process. A step whose
    record says running with nothing behind it reads as failed already, and
    there is nothing to stop.
    """
    for step in LOG_STEPS:
        record: StepRecord = state.record(step)
        if state.status(step) is StepStatus.RUNNING and record.is_alive and record.pid:
            return RunningStep(step, record.pid)
    return None


def stop_step(running: RunningStep, *, kill: bool = False) -> str:
    """Signal the step's process; returns one line saying what was sent.

    Raises :class:`OSError` when the signal could not be delivered, which the
    caller turns into its own kind of complaint (a toast, an exit code).
    """
    if not kill:
        os.kill(running.pid, signal.SIGTERM)
        return f"SIGTERM to pid {running.pid} ({running.step}); it stops after the units in flight"
    try:
        os.killpg(os.getpgid(running.pid), signal.SIGKILL)
        return f"SIGKILL to the process group of pid {running.pid} ({running.step})"
    except ProcessLookupError, PermissionError:
        # Not a group leader after all, or not ours: the supervisor alone.
        os.kill(running.pid, signal.SIGKILL)
        return f"SIGKILL to pid {running.pid} ({running.step})"
