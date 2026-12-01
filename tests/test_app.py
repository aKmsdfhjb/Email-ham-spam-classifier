"""End-to-end test: the Streamlit application must start and serve HTTP 200."""

from __future__ import annotations

import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
STARTUP_TIMEOUT = 60  # seconds


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _get(url: str) -> int:
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)


def test_streamlit_startup():
    """Launch `streamlit run app.py` on a free port and wait for HTTP 200."""
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        base = f"http://127.0.0.1:{port}"
        deadline = time.time() + STARTUP_TIMEOUT
        status = 0
        while time.time() < deadline:
            if proc.poll() is not None:
                output = proc.stdout.read() if proc.stdout else ""
                pytest.fail(
                    f"Streamlit exited early with code {proc.returncode}:\n{output}"
                )
            try:
                status = _get(base + "/")
            except (urllib.error.URLError, ConnectionError, OSError):
                status = 0
            if status == 200:
                break
            time.sleep(0.5)
        assert status == 200, f"Streamlit did not return 200 (last status={status})"

        # Health endpoint must report ok.
        deadline = time.time() + 15
        health = ""
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(
                    base + "/_stcore/health", timeout=5
                ) as resp:
                    health = resp.read().decode("utf-8", "replace").strip()
            except (urllib.error.URLError, ConnectionError, OSError):
                health = ""
            if health:
                break
            time.sleep(0.5)
        assert health == "ok", f"unexpected health response: {health!r}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:  # pragma: no cover
            proc.kill()
            proc.wait(timeout=15)
