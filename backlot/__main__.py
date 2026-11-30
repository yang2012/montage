"""Backlot CLI.

    python -m backlot open [project-id]   # start server if needed, open browser
    python -m backlot serve [--port N]    # run the server in the foreground

``open`` is idempotent and non-fatal by design: agents call it at pipeline
initialization and must continue the production even if it fails.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

from backlot import DEFAULT_PORT


def _port() -> int:
    try:
        return int(os.environ.get("BACKLOT_PORT", DEFAULT_PORT))
    except ValueError:
        return DEFAULT_PORT


def _server_alive(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.5) as resp:
            return resp.status == 200
    except Exception:
        return False


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _server_log_path() -> Path:
    """Where the detached server's stdout/stderr lands (per attempt)."""
    return _repo_root() / ".backlot" / "server.log"


def _venv_python() -> Path | None:
    """The repo's virtualenv interpreter, if it exists."""
    root = _repo_root() / ".venv"
    candidates = (
        root / "Scripts" / "python.exe",  # Windows
        root / "bin" / "python",  # POSIX
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _can_import_deps(interpreter: str) -> bool:
    """True when *interpreter* can actually run the board server."""
    try:
        proc = subprocess.run(
            [interpreter, "-c", "import fastapi, uvicorn"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=8,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _pick_interpreter() -> str:
    """Prefer the caller's interpreter, fall back to the repo venv.

    The board is often launched by an agent that ran a bare ``python -m
    backlot`` with a system interpreter that has uvicorn but not fastapi.
    Spawning that interpreter produced an instant, silent crash; the venv is
    the environment the server's dependencies are installed into.
    """
    candidates: list[str] = [sys.executable]
    venv = _venv_python()
    if venv is not None and str(venv) != sys.executable:
        candidates.append(str(venv))
    for candidate in candidates:
        if _can_import_deps(candidate):
            return candidate
    return sys.executable


def _read_log_tail(path: Path, max_lines: int = 15) -> list[str]:
    """Best-effort tail of the server log for startup-failure reporting."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return [line[:300] for line in lines if line.strip()][-max_lines:]


def _spawn_server(port: int) -> subprocess.Popen:
    """Start the server detached, keeping its output for failure diagnosis."""
    interpreter = _pick_interpreter()
    if interpreter != sys.executable:
        print(f"backlot: current interpreter lacks fastapi/uvicorn — using {interpreter}")
    log_path = _server_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [interpreter, "-m", "backlot", "serve", "--port", str(port)]
    kwargs: dict = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        kwargs["creationflags"] = (
            subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
        )
    else:
        kwargs["start_new_session"] = True
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        log.write(f"$ {' '.join(cmd)}\n")
        log.flush()
        kwargs["stdout"] = log
        kwargs["stderr"] = subprocess.STDOUT
        proc = subprocess.Popen(cmd, **kwargs)
    proc.backlot_interpreter = interpreter  # remembered for the retry hint
    return proc


def _report_failure(proc: subprocess.Popen | None, port: int) -> int:
    """Print why startup failed, then continue without the board."""
    if proc is not None and proc.poll() is not None:
        print("backlot: server exited during startup — continuing without the board")
    else:
        print("backlot: server did not come up in time — continuing without the board")
    tail = _read_log_tail(_server_log_path())
    if tail:
        print(f"backlot: last output from the server ({_server_log_path()}):")
        for line in tail:
            print(f"  {line}")
    interpreter = getattr(proc, "backlot_interpreter", None) or sys.executable
    print(f"backlot: retry in the foreground with: {interpreter} -m backlot serve --port {port}")
    return 1


def cmd_open(project_id: str | None) -> int:
    port = _port()
    if not _server_alive(port):
        try:
            proc = _spawn_server(port)
        except Exception as exc:
            print(f"backlot: could not start server ({exc}) — continuing without the board")
            return 1
        deadline = time.time() + 15
        while time.time() < deadline:
            # A dead child is a definitive failure: report it now instead of
            # waiting out the deadline and blaming the clock.
            if proc.poll() is not None:
                return _report_failure(proc, port)
            if _server_alive(port):
                break
            time.sleep(0.25)
        else:
            return _report_failure(proc, port)
    url = f"http://127.0.0.1:{port}/"
    if project_id:
        url = f"http://127.0.0.1:{port}/p/{project_id}"
    try:
        webbrowser.open(url)
    except Exception:
        pass
    print(f"backlot: {url}")
    return 0


def cmd_serve(port: int) -> int:
    import uvicorn

    uvicorn.run("backlot.server:app", host="127.0.0.1", port=port, log_level="warning")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="backlot", description=__doc__)
    sub = parser.add_subparsers(dest="command")

    p_open = sub.add_parser("open", help="open the board in the browser (starts server if needed)")
    p_open.add_argument("project_id", nargs="?", default=None)

    p_serve = sub.add_parser("serve", help="run the Backlot server in the foreground")
    p_serve.add_argument("--port", type=int, default=_port())

    args = parser.parse_args(argv)
    if args.command == "open":
        return cmd_open(args.project_id)
    if args.command == "serve":
        return cmd_serve(args.port)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
