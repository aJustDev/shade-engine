"""One city: where it stands, what it costs, and what it is doing right now.

Three tabs, answering the three questions that used to need three commands and
a memory. Steps is progress -- a bar fed by the event stream, not by parsing
prose, so "running" becomes "unit 19 of 85, eta 5h 23m". Config is every setting
with what it does, what it costs and where it was decided, and it is editable:
change the azimuth sectors and the price of the whole build moves under your
hands before you save. Log is the real output of whatever is running.

Everything launched from here is detached, so this screen can be closed at any
moment without touching the work.
"""

import os
import signal
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from rich.text import Text
from textual import work
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.screen import Screen
from textual.widgets import (
    DataTable,
    Footer,
    Header,
    ProgressBar,
    RichLog,
    Static,
    TabbedContent,
    TabPane,
)

from shade_core.config import CityConfig
from shade_pipeline.cityfile import PROTECTED, CityFileError, edit_city
from shade_pipeline.console.confirm import ConfirmScreen, DetailScreen, EditScreen
from shade_pipeline.console.cost import CostPanel
from shade_pipeline.console.jobs import (
    copy_to_system_clipboard,
    engine_argv,
    latest_phase,
    launch,
    progress_of,
)
from shade_pipeline.console.utilities import UtilitiesScreen
from shade_pipeline.console.utilities import to_argv as utility_argv
from shade_pipeline.preview import DEFAULT_WEB_PORT
from shade_pipeline.progress import format_bytes, format_duration
from shade_pipeline.purge import PurgePlan, execute_purge, plan_purge
from shade_pipeline.runstate import LOG_STEPS, RunState, StepStatus
from shade_pipeline.stop import find_running, stop_step

if TYPE_CHECKING:
    from shade_pipeline.console.app import ConsoleApp

REFRESH_SECONDS = 2.0

LOG_MAX_LINES = 5000
SILENCE_WARN_S = 60.0
"""How long a running step may print nothing before the log tab says so.

Twenty minutes of a blank pane on 2026-09-04 was a step waiting on a WFS, and
the pane had no way to say "still alive, just quiet". Sixty seconds is longer
than any unit of the sweep and shorter than anyone's patience.
"""

STATUS_STYLE: dict[StepStatus, str] = {
    StepStatus.PENDING: "dim",
    StepStatus.RUNNING: "bold cyan",
    StepStatus.DONE: "green",
    StepStatus.FAILED: "bold red",
    StepStatus.STALE: "yellow",
}

EDITABLE: tuple[str, ...] = (
    "name",
    "country",
    "timezone",
    "crs",
    "resolution_m",
    "horizon_sectors",
    "horizon_max_distance_m",
    "observer_height_m",
)
"""Top-level scalars the console offers to change.

``bbox`` and ``area`` are missing on purpose: they belong to ``shade-engine
area``, which is the only thing that knows how to snap a box to whole pixels and
keep the polygon consistent with it. ``id`` names everything already built.
"""

CASTS: dict[str, type] = {
    "resolution_m": float,
    "horizon_sectors": int,
    "horizon_max_distance_m": float,
    "observer_height_m": float,
}


def status_cell(status: StepStatus) -> Text:
    return Text(status.value, style=STATUS_STYLE.get(status, ""))


def error_cell() -> Text:
    """The cell for a city whose configuration cannot be read at all.

    Not a status: a city in this state has no status, because the file that
    would say what it is is the one that cannot be parsed.
    """
    return Text("error", style="bold red")


def first_line(error: Exception) -> str:
    """One line out of a message that may well be several.

    A YAML parser answers with the file, the line, the column and a caret
    under it, which is right in a terminal and too tall for a table cell.
    """
    lines = str(error).splitlines()
    return lines[0] if lines else error.__class__.__name__


class CityScreen(Screen[None]):
    """The steps, the settings and the live output of one city."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "app.pop_screen", "Back"),
        Binding("r", "run", "Run"),
        Binding("v", "preview", "Preview"),
        Binding("p", "publish", "Publish"),
        # Shifted, and not next to `p` by accident: this one deletes from a
        # production server, and a mistyped neighbour should not reach it.
        # Off the footer as well -- eight shortcuts do not fit in 80 columns,
        # and the two that leave are the rare one and the destructive one.
        # Both are still listed by `?`.
        Binding("U", "unpublish", "Unpublish", show=False),
        Binding("u", "utilities", "Utilities"),
        # Shifted and off the footer, like `U`: these two delete hours of
        # computation, and a mistyped `r` must not reach them.
        Binding("R", "rebuild", "Rebuild from scratch", show=False),
        Binding("D", "delete_local", "Delete local data", show=False),
        # Off the footer with the other two: eight shortcuts do not fit in 80
        # columns, and the Server tab says out loud which key fills it.
        Binding("s", "check_server", "Check server", show=False),
        Binding("y", "copy_log", "Copy log", show=False),
        # Off the footer like the others that did not fit. Twice is the
        # escalation: the first press asks, the second kills the process group
        # after a confirmation, and both are one `?` away.
        Binding("x", "stop", "Stop the running step", show=False),
    ]
    DEFAULT_CSS = """
    CityScreen #progress-row { height: auto; padding: 0 1; }
    CityScreen #progress-label { height: 1; color: $text-muted; }
    /* Every one of these three heights is a share of the tab and not the size
       of what it holds. `#config` was `height: auto`, so it grew with the
       number of settings -- sixteen of them plus a header -- and pushed the
       price off the bottom of an 80x24 terminal entirely. The panel that shows
       what a city costs while you change what decides it is the point of this
       screen, so it gets a floor and the table gets a ceiling. */
    CityScreen #config { height: 1fr; max-height: 50%; }
    CityScreen #explain { height: 5; padding: 1; background: $panel; }
    CityScreen #config-cost { height: 1fr; min-height: 8; }
    CityScreen #server { padding: 1; }
    CityScreen #log-status { height: 1; padding: 0 1; background: $panel; }
    CityScreen #log-status.quiet { background: $warning-darken-2; }
    """

    def __init__(self, city: str) -> None:
        super().__init__()
        self.city = city
        self._log_path: Path | None = None
        self._offset = 0
        self._stopping: int | None = None
        """Pid of a process already told to stop (a preview by `v`, a step by
        `x`), so a second press escalates or explains instead of signalling
        the same thing twice."""
        self._last_output_at: float | None = None
        """When the followed log last grew, for the silence line of the Log tab."""
        self._asked_server = False
        """Whether the Server tab has already made its one request."""

    # ---------------------------------------------------------------- layout

    def compose(self) -> ComposeResult:
        yield Header()
        with TabbedContent():
            with TabPane("Steps", id="steps-pane"):
                yield Vertical(
                    DataTable(id="steps", cursor_type="row"),
                    Vertical(
                        Static(id="progress-label"),
                        ProgressBar(id="progress", show_eta=False),
                        id="progress-row",
                    ),
                )
            with TabPane("Config", id="config-pane"):
                yield Vertical(
                    DataTable(id="config", cursor_type="row"),
                    Static(id="explain"),
                    CostPanel(id="config-cost"),
                )
            with TabPane("Server", id="server-pane"):
                yield Static(id="server")
            with TabPane("Log", id="log-pane"):
                # max_lines: the largest log under data/runs is 22 KB today and this
                # costs nothing, but a step that turns verbose would otherwise
                # grow this pane as far as the file goes.
                yield Vertical(
                    Static(id="log-status"),
                    RichLog(id="log", wrap=True, markup=False, max_lines=LOG_MAX_LINES),
                )
        yield Footer(show_command_palette=False)

    def on_mount(self) -> None:
        self.sub_title = self.city
        self.query_one("#server", Static).update(
            "press [b]s[/b] to ask the public API what it is serving for this city"
        )
        self.query_one("#steps", DataTable).add_columns("step", "status", "when", "took", "detail")
        self.query_one("#config", DataTable).add_columns("setting", "value", "")
        self.fill_config()
        self.refresh_steps()
        # Focus on the steps, which is what the screen opens on: without it the
        # arrows and enter go to the tab bar, and reading why a step failed
        # started with a tab keypress nothing announced.
        self.query_one("#steps", DataTable).focus()
        self.set_interval(REFRESH_SECONDS, self.refresh_steps)
        self.set_interval(1.0, self.tail_log)

    @property
    def console_app(self) -> ConsoleApp:
        from shade_pipeline.console.app import ConsoleApp

        assert isinstance(self.app, ConsoleApp)
        return self.app

    def state(self) -> RunState:
        return self.console_app.state_of(self.city)

    def config(self) -> CityConfig:
        return self.console_app.config_of(self.city)

    # ----------------------------------------------------------------- steps

    def refresh_steps(self) -> None:
        table = self.query_one("#steps", DataTable)
        try:
            state = self.state()
        except (OSError, ValueError) as error:
            # The file can break under a screen that is already showing it --
            # this runs every two seconds -- and there is no state to draw
            # without it: the digest of the config is part of every status.
            table.clear()
            table.add_row("config", error_cell(), "", "", Text(first_line(error)))
            return
        cursor = table.cursor_row
        table.clear()
        # LOG_STEPS, so `preview` gets a row. It is not part of the chain and
        # nothing goes stale because of it, but it is a process this screen can
        # start and stop, and a row is the only place its state is visible --
        # without one, five presses of `v` look exactly like one.
        for step in LOG_STEPS:
            record = state.record(step)
            status = state.status(step)
            detail = record.error or (state.stale_reason(step) or "")
            if step == "preview" and status is StepStatus.RUNNING:
                port = record.params.get("web_port", DEFAULT_WEB_PORT)
                detail = f"http://127.0.0.1:{port} (pid {record.pid})"
            elif status is StepStatus.RUNNING and record.pid == self._stopping:
                detail = f"pid {record.pid} (stopping)"
            elif status is StepStatus.FAILED and not record.error and record.pid:
                # The record still says running and nothing answers to its pid:
                # a supervisor that was killed, or died, without writing why.
                detail = f"process {record.pid} gone without a word"
            table.add_row(
                step,
                status_cell(status),
                "" if record.finished_at is None else record.finished_at.strftime("%d %b %H:%M"),
                "" if record.duration_s is None else f"{record.duration_s:.0f}s",
                Text(detail[:70]),
            )
        if 0 <= cursor < table.row_count:
            table.move_cursor(row=cursor)
        self.refresh_progress(state)
        self.follow_newest_log(state)

    def show_step_detail(self, row: int) -> None:
        """The whole of what a step has to say, since the cell holds 70 characters.

        The half of a failure that gets truncated is routinely the useful half:
        a coverage error names the tiles it is missing at the end of the
        sentence, not at the start.
        """
        if not 0 <= row < len(LOG_STEPS):
            return
        step = LOG_STEPS[row]
        try:
            state = self.state()
        except (OSError, ValueError) as error:
            self.app.push_screen(DetailScreen(f"{self.city}: {step}", str(error)))
            return
        record = state.record(step)
        lines = [f"status: {state.status(step).value}"]
        for label, value in (
            ("error", record.error),
            ("stale because", state.stale_reason(step)),
            ("log", record.log),
            ("events", record.events),
        ):
            if value:
                lines.append(f"{label}: {value}")
        if record.started_at is not None:
            when = record.started_at.strftime("%d %b %H:%M")
            took = "" if record.duration_s is None else f", took {record.duration_s:.0f}s"
            lines.append(f"started: {when}{took}")
        if len(lines) == 1:
            # Only the status, which is already the cell next to the cursor.
            self.notify(f"nothing more to show for {step}")
            return
        self.app.push_screen(DetailScreen(f"{self.city}: {step}", "\n".join(lines)))

    def refresh_progress(self, state: RunState) -> None:
        """Turn "running" into a position and an estimate, from the event stream."""
        label = self.query_one("#progress-label", Static)
        bar = self.query_one("#progress", ProgressBar)
        running = [step for step in LOG_STEPS if state.status(step) is StepStatus.RUNNING]
        if not running:
            label.update("nothing running")
            bar.update(total=100, progress=0)
            return
        # A preview has nothing to count and never ends on its own, so it must
        # not be mistaken for a step in flight when a build is also running.
        step = next((name for name in running if name != "preview"), running[0])
        if step == "preview":
            record = state.record("preview")
            where = f"http://127.0.0.1:{record.params.get('web_port', DEFAULT_WEB_PORT)}"
            stopping = " (stopping)" if record.pid == self._stopping else ""
            label.update(f"preview: serving {where}{stopping}")
            bar.update(total=100, progress=0)
            return
        progress = progress_of(state, step)
        if progress is None:
            phase = latest_phase(state, step)
            stopping = " (stopping)" if state.record(step).pid == self._stopping else ""
            label.update(f"{step}: {phase or 'starting'}{stopping}")
            bar.update(total=100, progress=0)
            return
        phase = latest_phase(state, step)
        prefix = f"{step} ({phase})" if phase else step
        stopping = " (stopping)" if state.record(step).pid == self._stopping else ""
        label.update(f"{prefix}: {progress.describe()}{stopping}")
        bar.update(total=progress.total, progress=progress.done)

    # ---------------------------------------------------------------- config

    def fill_config(self) -> None:
        table = self.query_one("#config", DataTable)
        table.clear()
        try:
            config = self.config()
        except (OSError, ValueError) as error:
            table.add_row("error", Text(first_line(error)), "")
            return
        for name in CityConfig.model_fields:
            value = getattr(config, name, None)
            table.add_row(
                name,
                Text("-" if value is None else str(value)),
                "edit" if name in EDITABLE else Text("locked", style="dim"),
                key=name,
            )
        self.query_one("#config-cost", CostPanel).show(
            config, config_path=self.console_app.cities_dir / f"{self.city}.yaml"
        )

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id != "config" or event.row_key.value is None:
            return
        self.explain(str(event.row_key.value))

    def explain(self, name: str) -> None:
        if name not in CityConfig.model_fields:
            return
        explanation = CityConfig.explain(name)
        lines = [f"[b]{name}[/b]  {explanation.get('description', '')}"]
        if "default" in explanation:
            lines.append(f"default: {explanation['default']}")
        if "cost" in explanation:
            lines.append(f"cost: {explanation['cost']}")
        if "doc" in explanation:
            lines.append(f"decided in: shade-docs {explanation['doc']}")
        if name in PROTECTED:
            lines.append("[dim]not editable here: it belongs to `shade-engine area`[/dim]")
        self.query_one("#explain", Static).update("\n".join(lines))

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        if event.data_table.id == "steps":
            self.show_step_detail(event.cursor_row)
            return
        if event.data_table.id != "config" or event.row_key.value is None:
            return
        name = str(event.row_key.value)
        if name not in EDITABLE:
            self.notify(f"{name} is not editable here", severity="warning")
            return
        current = getattr(self.config(), name, "")
        explanation = CityConfig.explain(name)
        self.app.push_screen(
            EditScreen(
                name, str(current), explanation.get("cost", explanation.get("description", ""))
            ),
            lambda value: self.save_setting(name, value),
        )

    def save_setting(self, name: str, value: str | None) -> None:
        if value is None:
            return
        cast = CASTS.get(name, str)
        try:
            typed: Any = cast(value)
        except ValueError:
            self.notify(f"{value!r} is not a {cast.__name__}", severity="error")
            return
        path = self.console_app.cities_dir / f"{self.city}.yaml"
        try:
            edit_city(path, name, typed)
        except (CityFileError, OSError) as error:
            self.notify(str(error), severity="error")
            return
        # The digest moves with the file, so anything built from the old value
        # turns stale by itself -- no one has to remember that it did.
        self.notify(f"{name} = {typed}")
        self.fill_config()
        self.refresh_steps()

    # ------------------------------------------------------------------- log

    def follow_newest_log(self, state: RunState) -> None:
        candidates = [
            (record.started_at, Path(record.log))
            # LOG_STEPS and not CHAIN: preview writes a log too, and it is the
            # one you are most likely to be reading while it runs.
            for step in LOG_STEPS
            if (record := state.record(step)).log
            and record.started_at
            # A record can name a log that was never written: a step that died
            # before it opened one is still the newest record there is, and
            # following it leaves this tab blank with no explanation.
            and Path(record.log).exists()
        ]
        if not candidates:
            return
        newest = max(candidates)[1]
        if newest != self._log_path:
            self._log_path = newest
            self._offset = 0
            self.query_one("#log", RichLog).clear()

    def tail_log(self) -> None:
        if self._log_path is None or not self._log_path.exists():
            self.refresh_log_status()
            return
        first = self._offset == 0
        with self._log_path.open(encoding="utf-8", errors="replace") as handle:
            handle.seek(self._offset)
            fresh = handle.read()
            self._offset = handle.tell()
        if fresh:
            # The first read of a log is its history, not output happening now;
            # for that the file's own clock is the truth and the status line
            # falls back to it until the log actually grows under our eyes.
            self._last_output_at = None if first else time.monotonic()
            pane = self.query_one("#log", RichLog)
            for line in fresh.splitlines():
                pane.write(line)
        self.refresh_log_status()

    def refresh_log_status(self) -> None:
        """The line above the log: what is running, where it is, and since when it is quiet.

        A step that prints nothing is not a step that is doing nothing -- a
        WFS window can take a minute, a render unit eight -- but a blank pane
        cannot tell the two apart, and on 2026-09-04 it did not for twenty
        minutes. This line reads the same event stream the Steps tab does, so
        the phase and the count are there even when the log is not, and it
        turns yellow once the silence passes :data:`SILENCE_WARN_S`.
        """
        status = self.query_one("#log-status", Static)
        try:
            state = self.state()
        except OSError, ValueError:
            status.update("")
            return
        running = [
            step
            for step in LOG_STEPS
            if step != "preview" and state.status(step) is StepStatus.RUNNING
        ]
        if not running:
            status.remove_class("quiet")
            status.update("nothing running" if self._log_path is None else f"{self._log_path.name}")
            return
        step = running[0]
        parts = [step]
        phase = latest_phase(state, step)
        progress = progress_of(state, step)
        if phase:
            parts.append(phase)
        if progress is not None:
            parts.append(progress.describe())
        if self._last_output_at is None:
            # Followed since the log was opened, or the log has not grown since
            # this screen opened: the file's own clock is the best there is.
            quiet = self._quiet_since_file()
        else:
            quiet = time.monotonic() - self._last_output_at
        if quiet is not None:
            parts.append(f"last output {format_duration(quiet)} ago")
        status.set_class(quiet is not None and quiet >= SILENCE_WARN_S, "quiet")
        status.update(" . ".join(parts))

    def _quiet_since_file(self) -> float | None:
        if self._log_path is None:
            return None
        try:
            return max(0.0, time.time() - self._log_path.stat().st_mtime)
        except OSError:
            return None

    # --------------------------------------------------------------- actions

    def action_run(self) -> None:
        # The dialog computes how many render workers fit in memory, which is
        # what brings `tiles` and `grid` -- and the geospatial stack -- along.
        # A city screen that is only being looked at should not pay for it.
        from shade_pipeline.console.launch import LaunchScreen

        app = self.console_app
        if app.is_busy(self.city):
            self.notify(f"{self.city} already has a step running", severity="warning")
            return
        self.app.push_screen(
            LaunchScreen(self.city, self.config(), self.state().preferences), self.start_chain
        )

    def start_chain(self, options: dict[str, Any] | None) -> None:
        from shade_pipeline.console.launch import to_argv

        if options is None:
            return
        app = self.console_app
        self.state().remember(options)
        pid = launch(
            engine_argv(
                *to_argv(
                    self.city,
                    options,
                    cities_dir=app.cities_dir,
                    output_root=app.output_root,
                    data_root=app.data_root,
                )
            )
        )
        self.notify(f"{self.city}: building as pid {pid}")
        self.refresh_steps()

    # --------------------------------------------------------------- purging

    def purge_plan(self) -> PurgePlan:
        app = self.console_app
        return plan_purge(
            self.city,
            output_root=app.output_root,
            data_root=app.data_root,
            state=self.state(),
        )

    def action_rebuild(self) -> None:
        """Delete what is here and build it again: one act, one name.

        It used to be two switches (`force` and `no-resume`) that nobody could
        have known were the pair, and they were not: the tile render already
        refuses to reuse a pyramid whose artifacts moved. What a rebuild from
        scratch really needs is removing what the next build will *not*
        overwrite, and that is a deletion, not a flag.

        The order is deliberate: how to build it, then what disappears, then
        yes. The destructive question is the last one asked.
        """
        from shade_pipeline.console.launch import LaunchScreen

        app = self.console_app
        if app.is_busy(self.city):
            self.notify(f"{self.city} already has a step running", severity="warning")
            return
        self.app.push_screen(
            LaunchScreen(self.city, self.config(), self.state().preferences), self.confirm_rebuild
        )

    def confirm_rebuild(self, options: dict[str, Any] | None) -> None:
        if options is None:
            return
        plan = self.purge_plan()
        chosen = dict(options, force=True)
        self.app.push_screen(
            ConfirmScreen(
                f"Rebuild {self.city} from scratch",
                f"{plan.render()}\n\nthen: build it again from step one, --force",
                "Delete and rebuild",
            ),
            lambda confirmed: self.do_purge(confirmed, plan, chosen),
        )

    def action_delete_local(self) -> None:
        """The same deletion without the rebuild: give the disk back, keep the record."""
        app = self.console_app
        if app.is_busy(self.city):
            self.notify(f"{self.city} has a step running", severity="warning")
            return
        plan = self.purge_plan()
        self.app.push_screen(
            ConfirmScreen(f"Delete {self.city}'s local data", plan.render(), "Delete"),
            lambda confirmed: self.do_purge(confirmed, plan, None),
        )

    def do_purge(
        self, confirmed: bool | None, plan: PurgePlan, options: dict[str, Any] | None
    ) -> None:
        if not confirmed:
            return
        if not plan.removed and options is None:
            self.notify("nothing to delete")
            return
        self.purge_now(plan, options)

    @work(thread=True, group="purge", exclusive=True)
    def purge_now(self, plan: PurgePlan, options: dict[str, Any] | None) -> None:
        """In a thread: removing a rebuilt city is gigabytes of unlink()."""
        execute_purge(plan, self.state())
        self.app.call_from_thread(self.notify, f"{self.city}: {format_bytes(plan.freed)} deleted")
        if options is not None:
            self.app.call_from_thread(self.start_chain, options)
        self.app.call_from_thread(self.refresh_steps)

    def action_preview(self) -> None:
        """Start a preview, or stop the one already running.

        A toggle rather than a launcher because a preview does not stop by
        itself, and pressing this three times used to leave three of them: the
        second and third could not take port 5173, so vite walked forward to
        5174 and 5175 while the browser stayed on 5173 showing the first.
        """
        app = self.console_app
        state = self.state()
        running = state.record("preview")
        # `is_alive` and not "the record says running": what happens next is a
        # SIGTERM, and a recycled pid belongs to somebody else's process.
        if running.is_alive and running.pid:
            # Shutting the servers down takes a few seconds, and the record does
            # not change until it is over. Signalling again in the meantime does
            # not help and used to stack up a toast per press.
            if running.pid == self._stopping:
                self.notify(f"already stopping pid {running.pid}")
                return
            try:
                os.kill(running.pid, signal.SIGTERM)
            except OSError as error:
                self.notify(f"could not stop pid {running.pid}: {error}", severity="error")
                return
            self._stopping = running.pid
            self.notify(f"stopping the preview (pid {running.pid})")
            self.refresh_steps()
            return
        pid = launch(
            engine_argv(
                "preview",
                self.city,
                "--cities-dir",
                str(app.cities_dir),
                "--output-root",
                str(app.output_root),
                "--data-root",
                str(app.data_root),
            )
        )
        self.notify(
            f"preview on http://127.0.0.1:{DEFAULT_WEB_PORT} (pid {pid}); press v again to stop it"
        )

    def action_stop(self) -> None:
        """Stop the step that is running: ask first, kill on the second press.

        The first `x` sends SIGTERM to the supervisor, which records the step as
        failed with "stopped by the operator" and lets the units in flight
        finish -- a tile unit can take minutes, and that wait is the price of
        a clean record. The second `x`, while the same pid is still alive, is
        the escalation: after a confirmation, SIGKILL to the whole process
        group. Nothing is written by a killed supervisor, and the row says so.
        """
        try:
            running = find_running(self.state())
        except (OSError, ValueError) as error:
            self.notify(str(error), severity="error")
            return
        if running is None:
            self.notify(f"{self.city}: nothing is running")
            return
        if running.pid == self._stopping:
            self.app.push_screen(
                ConfirmScreen(
                    f"Kill {running.step} now",
                    f"pid {running.pid} was already asked to stop and is still alive.\n\n"
                    f"SIGKILL ends it and its workers this instant: the units in flight "
                    f"are lost (a resumed render skips only the finished ones) and the "
                    f"step is left failed without a reason.",
                    "Kill it",
                ),
                lambda confirmed: self.kill_now(confirmed, running),
            )
            return
        try:
            sent = stop_step(running)
        except OSError as error:
            self.notify(f"could not stop pid {running.pid}: {error}", severity="error")
            return
        self._stopping = running.pid
        self.notify(f"{sent}; press x again to kill it")
        self.refresh_steps()

    def kill_now(self, confirmed: bool, running: Any) -> None:
        if not confirmed:
            return
        try:
            sent = stop_step(running, kill=True)
        except OSError as error:
            self.notify(f"could not kill pid {running.pid}: {error}", severity="error")
            return
        self.notify(sent)
        self.refresh_steps()

    def action_publish(self) -> None:
        """Show the plan in full, then ask. Publishing is never automatic."""
        app = self.console_app
        plan = app.publish_plan(self.city)
        if isinstance(plan, str):
            self.notify(plan, severity="error")
            return
        self.app.push_screen(
            ConfirmScreen(f"Publish {self.city}", plan.render(), "Publish"),
            self.do_publish,
        )

    def do_publish(self, confirmed: bool | None) -> None:
        if not confirmed:
            return
        app = self.console_app
        pid = launch(
            engine_argv(
                "publish",
                self.city,
                "--cities-dir",
                str(app.cities_dir),
                "--output-root",
                str(app.output_root),
                "--data-root",
                str(app.data_root),
            )
        )
        self.notify(f"{self.city}: publishing as pid {pid}")

    def action_unpublish(self) -> None:
        """Show what would be deleted, then ask. Same gate as publish, higher stakes."""
        app = self.console_app
        plan = app.unpublish_plan(self.city)
        if isinstance(plan, str):
            self.notify(plan, severity="error")
            return
        self.app.push_screen(
            ConfirmScreen(f"Unpublish {self.city}", plan.render(), "Delete from the server"),
            self.do_unpublish,
        )

    def do_unpublish(self, confirmed: bool | None) -> None:
        if not confirmed:
            return
        app = self.console_app
        pid = launch(
            engine_argv(
                "unpublish",
                self.city,
                "--cities-dir",
                str(app.cities_dir),
                "--data-root",
                str(app.data_root),
            )
        )
        self.notify(f"{self.city}: removing from the server as pid {pid}")

    def action_copy_log(self) -> None:
        """Put the whole current log on the clipboard, by whichever route works.

        Dragging with the mouse selects too, and Textual copies that -- but over
        ssh, in a multiplexer, or in a terminal that grabs the mouse itself,
        which of those works varies. A traceback is exactly the thing you want
        to paste somewhere else, so this tries both routes it has: `clip.exe`
        under WSL, which the terminal cannot decline, and OSC 52, which it can.

        Neither is a promise. The message names the file for the case where
        nothing arrives, because a copy that silently did not happen is worse
        than one that says where the text is.
        """
        if self._log_path is None or not self._log_path.exists():
            self.notify("no log to copy yet", severity="warning")
            return
        text = self._log_path.read_text(encoding="utf-8", errors="replace")
        self.app.copy_to_clipboard(text)
        lines = len(text.splitlines())
        if copy_to_system_clipboard(text):
            self.notify(f"copied {lines} lines from {self._log_path.name}")
            return
        self.notify(
            f"copied {lines} lines by OSC 52; if nothing pasted, the log is {self._log_path}"
        )

    # ---------------------------------------------------------------- server

    def on_tabbed_content_tab_activated(self, event: TabbedContent.TabActivated) -> None:
        """Ask once, when somebody actually looks at the tab.

        Not on mount: opening a city must stay a filesystem read, and most of
        the time the question being asked of this screen is a local one.
        """
        if event.pane.id == "server-pane" and not self._asked_server:
            self.action_check_server()

    def action_check_server(self) -> None:
        app = self.console_app
        self._asked_server = True
        self.query_one("#server", Static).update("asking the server...")
        self.check_server(app.output_root, app.base_url)

    @work(thread=True, group="server", exclusive=True)
    def check_server(self, output_root: Path, base_url: str) -> None:
        """The comparison, off the event loop; see shade_pipeline.deployed."""
        from shade_pipeline.deployed import survey

        report = survey([self.city], output_root=output_root, base_url=base_url)[0]
        self.app.call_from_thread(
            self.query_one("#server", Static).update, f"{base_url}\n\n{report.describe()}"
        )

    def action_utilities(self) -> None:
        self.app.push_screen(UtilitiesScreen(self.city), self.run_utility)

    def run_utility(self, chosen: tuple[str, str] | None) -> None:
        if chosen is None:
            return
        utility, argument = chosen
        app = self.console_app
        pid = launch(
            engine_argv(
                *utility_argv(
                    utility,
                    self.city,
                    argument,
                    cities_dir=app.cities_dir,
                    output_root=app.output_root,
                )
            )
        )
        self.notify(f"{utility} running as pid {pid}")
