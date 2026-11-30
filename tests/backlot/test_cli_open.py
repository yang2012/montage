"""``backlot open`` must fail fast and explain why — never 15s of silence.

Regression guard for the failure where a detached server died immediately
(missing fastapi in the calling interpreter, or a port already in use) and the
CLI waited out its full deadline before reporting only "did not come up".
"""

from __future__ import annotations

import sys

from backlot import __main__ as cli


class _DeadProc:
    """Stand-in for a Popen whose child already exited."""

    backlot_interpreter = "/usr/bin/python3"

    def __init__(self, exit_code: int = 1) -> None:
        self._exit_code = exit_code

    def poll(self):
        return self._exit_code


def _patch(monkeypatch, tmp_path, proc):
    log = tmp_path / "server.log"
    log.write_text(
        "Traceback (most recent call last):\n"
        "ModuleNotFoundError: No module named 'fastapi'\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "_server_alive", lambda port: False)
    monkeypatch.setattr(cli, "_spawn_server", lambda port: proc)
    monkeypatch.setattr(cli, "_server_log_path", lambda: log)
    return log


def test_cmd_open_reports_dead_child_immediately(monkeypatch, tmp_path, capsys):
    _patch(monkeypatch, tmp_path, _DeadProc())
    rc = cli.cmd_open("demo")
    out = capsys.readouterr().out
    assert rc == 1
    assert "exited during startup" in out
    assert "ModuleNotFoundError" in out


def test_report_failure_suggests_the_interpreter_that_failed(monkeypatch, tmp_path, capsys):
    _patch(monkeypatch, tmp_path, _DeadProc())
    cli._report_failure(_DeadProc(), 4750)
    out = capsys.readouterr().out
    assert "/usr/bin/python3 -m backlot serve --port 4750" in out


def test_pick_interpreter_falls_back_to_venv(monkeypatch, tmp_path):
    fake = tmp_path / "python"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setattr(cli, "_venv_python", lambda: fake)
    monkeypatch.setattr(cli, "_can_import_deps", lambda path: path == str(fake))
    assert cli._pick_interpreter() == str(fake)


def test_pick_interpreter_prefers_callers_interpreter(monkeypatch):
    monkeypatch.setattr(cli, "_can_import_deps", lambda path: True)
    assert cli._pick_interpreter() == sys.executable


def test_log_tail_is_bounded(tmp_path):
    log = tmp_path / "server.log"
    log.write_text("\n".join(f"line {i}" for i in range(40)) + "\n", encoding="utf-8")
    assert cli._read_log_tail(log, max_lines=5) == [f"line {i}" for i in range(35, 40)]
