"""Shared LAN SSH/SCP helpers for DGX Spark local inference executors.

Enforces direct LAN connectivity without proxy hijacking (`ProxyCommand=none`,
`ProxyJump=none`) and strips proxy env vars + enables HuggingFace/Transformers
offline flags inside remote worker processes.
"""

from __future__ import annotations

import errno
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

DEFAULT_SPARK_SSH_HOST = "spark-justin"

SSH_BASE_OPTIONS: tuple[str, ...] = (
    "-o",
    "BatchMode=yes",
    "-o",
    "ProxyCommand=none",
    "-o",
    "ProxyJump=none",
    "-o",
    "ClearAllForwardings=yes",
)

OFFLINE_REMOTE_ENV_PREFIX = (
    "env -u http_proxy -u https_proxy -u all_proxy "
    "-u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY "
    "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 NO_PROXY=*"
)

_REACHABILITY_CACHE: dict[tuple[str, int], tuple[float, bool]] = {}
_REACHABILITY_TTL_SECONDS = 15.0
_LAST_PROBE_ERROR: dict[str, str] = {}
_LAST_PROBE_BLOCKED_BY_SANDBOX: dict[str, bool] = {}


def resolve_spark_ssh_host(explicit_host: str | None = None) -> str:
    """Resolve target Spark SSH host alias or LAN IP."""
    if explicit_host and explicit_host.strip():
        return explicit_host.strip()
    env_host = os.environ.get("SPARK_SSH_HOST", "").strip()
    return env_host or DEFAULT_SPARK_SSH_HOST


def clear_spark_reachability_cache() -> None:
    """Clear cached SSH probe state (useful in tests)."""
    _REACHABILITY_CACHE.clear()
    _LAST_PROBE_ERROR.clear()
    _LAST_PROBE_BLOCKED_BY_SANDBOX.clear()


def last_spark_ssh_error(host: str | None = None) -> str | None:
    """Return the last SSH probe error recorded for *host* (if any)."""
    return _LAST_PROBE_ERROR.get(resolve_spark_ssh_host(host))


def spark_ssh_blocked_by_sandbox(host: str | None = None) -> bool:
    """Return True if the last SSH probe failed due to OS sandbox EPERM."""
    return bool(_LAST_PROBE_BLOCKED_BY_SANDBOX.get(resolve_spark_ssh_host(host), False))


def spark_ssh_reachable(
    host: str | None = None,
    *,
    timeout: float = 2.5,
) -> bool:
    """Return True if non-interactive SSH to Spark succeeds quickly."""
    if os.environ.get("SPARK_LOCAL_DISABLED", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }:
        return False
    if shutil.which("ssh") is None:
        return False

    target = resolve_spark_ssh_host(host)
    cache_key = (target, id(subprocess.run))
    now = time.monotonic()
    cached = _REACHABILITY_CACHE.get(cache_key)
    if cached is not None and (now - cached[0]) < _REACHABILITY_TTL_SECONDS:
        return cached[1]

    connect_timeout = max(1, int(timeout))
    cmd = [
        "ssh",
        *SSH_BASE_OPTIONS,
        "-o",
        f"ConnectTimeout={connect_timeout}",
        target,
        "true",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout + 1.0,
            check=False,
        )
        ok = proc.returncode == 0
        if ok:
            _LAST_PROBE_ERROR.pop(target, None)
            _LAST_PROBE_BLOCKED_BY_SANDBOX[target] = False
        else:
            err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
            _LAST_PROBE_ERROR[target] = err
            _LAST_PROBE_BLOCKED_BY_SANDBOX[target] = "operation not permitted" in err.lower()
    except (OSError, subprocess.SubprocessError) as exc:
        ok = False
        err = f"{type(exc).__name__}: {exc}"
        _LAST_PROBE_ERROR[target] = err
        _LAST_PROBE_BLOCKED_BY_SANDBOX[target] = (
            isinstance(exc, PermissionError)
            or getattr(exc, "errno", None) == errno.EPERM
            or "operation not permitted" in err.lower()
        )

    _REACHABILITY_CACHE[cache_key] = (now, ok)
    return ok


def ssh_run(
    remote_command: str,
    *,
    host: str | None = None,
    timeout: int = 300,
    connect_timeout: int = 8,
    offline_env: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run a command on Spark over direct LAN SSH."""
    target = resolve_spark_ssh_host(host)
    wrapped = (
        f"{OFFLINE_REMOTE_ENV_PREFIX} bash -lc {shlex.quote(remote_command)}"
        if offline_env
        else remote_command
    )
    cmd = [
        "ssh",
        *SSH_BASE_OPTIONS,
        "-o",
        f"ConnectTimeout={connect_timeout}",
        target,
        wrapped,
    ]
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def scp_to_spark(
    local_path: Path,
    remote_path: str,
    *,
    host: str | None = None,
    timeout: int = 120,
    connect_timeout: int = 8,
) -> None:
    """Copy a local file to Spark over direct LAN SCP."""
    target = resolve_spark_ssh_host(host)
    cmd = [
        "scp",
        "-q",
        *SSH_BASE_OPTIONS,
        "-o",
        f"ConnectTimeout={connect_timeout}",
        str(local_path),
        f"{target}:{remote_path}",
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"SCP upload to {target}:{remote_path} failed (exit {proc.returncode}): {detail}"
        )


def scp_from_spark(
    remote_path: str,
    local_path: Path,
    *,
    host: str | None = None,
    timeout: int = 120,
    connect_timeout: int = 8,
) -> None:
    """Copy a remote file from Spark to local disk over direct LAN SCP."""
    target = resolve_spark_ssh_host(host)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "scp",
        "-q",
        *SSH_BASE_OPTIONS,
        "-o",
        f"ConnectTimeout={connect_timeout}",
        f"{target}:{remote_path}",
        str(local_path),
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(
            f"SCP download from {target}:{remote_path} failed (exit {proc.returncode}): {detail}"
        )
