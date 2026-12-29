"""Localhost dashboard server hosting the digest-to-podcast workflow without a console window."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse


from profiles import DEFAULT_USER_PROFILE, USER_PROFILES, get_user_profile


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
DEFAULT_LOGS_DIR = PROJECT_ROOT / "logs"
DEFAULT_DASHBOARD_PORT = 8765
DEFAULT_SHUTDOWN_DELAY = 20.0
DEFAULT_ERROR_SHUTDOWN_DELAY = 45.0
DEFAULT_PYTHON_EXE = (
    APP_DIR / ".venv" / "Scripts" / "python.exe"
    if sys.platform == "win32"
    else APP_DIR / ".venv" / "bin" / "python"
)
DEFAULT_PIPELINE_SCRIPT = APP_DIR / "digest_to_podcast.py"


def _cleanup_selector_containers() -> None:
    """Best-effort cleanup of any ephemeral Cloudflare tunnel container left by a stopped run."""
    creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        listed = subprocess.run(
            ["docker", "ps", "-q", "--filter", "name=nlm_selector_"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
            check=False,
            creationflags=creation_flags,
        )
        ids = [ln.strip() for ln in (listed.stdout or "").splitlines() if ln.strip()]
        if ids:
            subprocess.run(
                ["docker", "rm", "-f", *ids],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
                check=False,
                creationflags=creation_flags,
            )
    except Exception:
        pass


class RunManager:
    """Manages the pipeline child process, live console log capture, status JSON, and auto-shutdown."""

    def __init__(
        self,
        *,
        script_args: list[str],
        logs_dir: Path = DEFAULT_LOGS_DIR,
        python_exe: Path | None = None,
        script_path: Path | None = None,
        command_override: list[str] | None = None,
        shutdown_delay: float = DEFAULT_SHUTDOWN_DELAY,
        error_shutdown_delay: float = DEFAULT_ERROR_SHUTDOWN_DELAY,
        auto_shutdown: bool = True,
        on_shutdown_request: Callable[[], None] | None = None,
    ) -> None:
        self.script_args = list(script_args)
        self.logs_dir = Path(logs_dir)
        self.python_exe = python_exe or (
            DEFAULT_PYTHON_EXE if DEFAULT_PYTHON_EXE.exists() else Path(sys.executable)
        )
        self.script_path = script_path or DEFAULT_PIPELINE_SCRIPT
        self.command_override = list(command_override) if command_override is not None else None
        self.shutdown_delay = max(0.0, float(shutdown_delay))
        self.error_shutdown_delay = max(0.0, float(error_shutdown_delay))
        self.auto_shutdown = bool(auto_shutdown)
        self.on_shutdown_request = on_shutdown_request

        self.logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self._initial_profile = self._detect_initial_profile()
        self.log_file_path = self.logs_dir / f"run_{self._initial_profile}_{stamp}.log"

        self._temp_dir = tempfile.TemporaryDirectory(prefix="nlm_dashboard_")
        self.status_file_path = Path(self._temp_dir.name) / "status.json"

        self._lock = threading.Lock()
        self._logs: list[dict[str, Any]] = []
        self._next_seq = 0
        self._lifecycle = "starting"
        self._exit_code: int | None = None
        self._started_at: str | None = None
        self._finished_at: str | None = None
        self._shutdown_at_epoch: float | None = None
        self._auto_shutdown_cancelled = False
        self._server_stopping = False
        self._stop_requested = False
        self._cached_pipeline_status: dict[str, Any] = {}

        self._proc: subprocess.Popen[str] | None = None
        self._log_fh: Any = None
        self._reader_thread: threading.Thread | None = None
        self._shutdown_thread: threading.Thread | None = None

    def _build_command(self) -> list[str]:
        if self.command_override is not None:
            return [
                arg.replace("{status_file}", str(self.status_file_path))
                for arg in self.command_override
            ]
        return [
            str(self.python_exe),
            "-u",
            str(self.script_path),
            "--status-file",
            str(self.status_file_path),
            *self.script_args,
        ]

    def _detect_initial_mode(self) -> str:
        lowered = {a.lower() for a in self.script_args}
        if "--continue" in lowered or "--resume" in lowered or "--continue-from" in lowered:
            return "continue"
        if "--dry-run" in lowered:
            return "dry-run"
        return "normal"

    def _detect_initial_profile(self) -> str:
        for idx, arg in enumerate(self.script_args):
            low = arg.lower()
            if low == "--user-profile" and idx + 1 < len(self.script_args):
                val = self.script_args[idx + 1].strip().lower()
                if val in USER_PROFILES:
                    return val
            if low.startswith("--user-profile="):
                val = low.split("=", 1)[1].strip()
                if val in USER_PROFILES:
                    return val
        return DEFAULT_USER_PROFILE

    def _append_log_line(self, raw_line: str) -> None:
        line = raw_line.rstrip("\r\n")
        now_str = dt.datetime.now().strftime("%H:%M:%S")
        with self._lock:
            seq = self._next_seq
            self._next_seq += 1
            self._logs.append({"seq": seq, "ts": now_str, "line": line})
            if len(self._logs) > 5000:
                self._logs = self._logs[-4000:]
            fh = self._log_fh
            if fh is not None:
                try:
                    fh.write(f"[{now_str}] {line}\n")
                    fh.flush()
                except Exception:
                    pass

    def _read_status_file_locked(self) -> dict[str, Any]:
        if self.status_file_path.exists():
            try:
                data = json.loads(self.status_file_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._cached_pipeline_status = data
            except Exception:
                pass
        return dict(self._cached_pipeline_status)

    def start(self) -> None:
        with self._lock:
            if self._proc is not None or self._lifecycle != "starting":
                return
            self._started_at = dt.datetime.now(dt.timezone.utc).isoformat()
            self._lifecycle = "running"
            self._log_fh = self.log_file_path.open("w", encoding="utf-8", errors="replace")
            cmd = self._build_command()
            self._log_fh.write(f"=== NotebookLM Digest Run Started ({dt.datetime.now().isoformat(timespec='seconds')}) ===\n")
            self._log_fh.write(f"Command: {' '.join(cmd)}\n")
            self._log_fh.write("=" * 72 + "\n")
            self._log_fh.flush()

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"

            creation_flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=creation_flags,
            )

        self._reader_thread = threading.Thread(
            target=self._pump_output,
            name="PipelineLogReader",
            daemon=True,
        )
        self._reader_thread.start()

    def _pump_output(self) -> None:
        proc = self._proc
        assert proc is not None
        try:
            if proc.stdout is not None:
                for line in proc.stdout:
                    self._append_log_line(line)
        except Exception as exc:
            self._append_log_line(f"[dashboard error] Log stream interrupted: {exc}")
        finally:
            rc = proc.wait()
            with self._lock:
                self._read_status_file_locked()
                self._exit_code = int(rc)
                self._finished_at = dt.datetime.now(dt.timezone.utc).isoformat()
                if self._stop_requested:
                    self._lifecycle = "cancelled"
                elif rc == 0:
                    pipeline_stage = str(self._cached_pipeline_status.get("stage") or "")
                    self._lifecycle = "cancelled" if pipeline_stage == "cancelled" else "completed"
                else:
                    self._lifecycle = "failed"

                delay = self.shutdown_delay if rc == 0 else self.error_shutdown_delay
                should_schedule = self.auto_shutdown and not self._auto_shutdown_cancelled and not self._server_stopping
                if should_schedule:
                    self._shutdown_at_epoch = time.monotonic() + delay
                else:
                    self._shutdown_at_epoch = None

                if self._log_fh is not None:
                    try:
                        self._log_fh.write("=" * 72 + "\n")
                        self._log_fh.write(
                            f"=== Finished ({self._lifecycle}, exit_code={rc}) at "
                            f"{dt.datetime.now().isoformat(timespec='seconds')} ===\n"
                        )
                        self._log_fh.flush()
                    except Exception:
                        pass

                lifecycle = self._lifecycle
                if self._log_fh is not None:
                    try:
                        self._log_fh.close()
                    except Exception:
                        pass
                    self._log_fh = None

            if should_schedule and self.on_shutdown_request is not None:
                self._shutdown_thread = threading.Thread(
                    target=self._shutdown_countdown_worker,
                    args=(delay,),
                    name="AutoShutdownTimer",
                    daemon=True,
                )
                self._shutdown_thread.start()

            if lifecycle == "cancelled":
                _cleanup_selector_containers()

    def _shutdown_countdown_worker(self, delay: float) -> None:
        deadline = time.monotonic() + delay
        while time.monotonic() < deadline:
            with self._lock:
                if self._auto_shutdown_cancelled or self._server_stopping:
                    return
            time.sleep(0.2)
        with self._lock:
            if self._auto_shutdown_cancelled or self._server_stopping:
                return
            self._server_stopping = True
        if self.on_shutdown_request is not None:
            self.on_shutdown_request()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            pipeline = self._read_status_file_locked()
            shutdown_remaining: float | None = None
            if self._shutdown_at_epoch is not None and not self._auto_shutdown_cancelled:
                shutdown_remaining = max(0.0, self._shutdown_at_epoch - time.monotonic())

            mode = str(pipeline.get("mode") or self._detect_initial_mode())
            user_profile = str(pipeline.get("user_profile") or self._initial_profile)
            try:
                resolved_profile = get_user_profile(user_profile)
                default_display = resolved_profile.display_name
                default_notify = resolved_profile.notify_mode
            except ValueError:
                default_display = user_profile.title()
                default_notify = "none"
            profile_display = str(pipeline.get("profile_display") or default_display)
            notify_mode = str(pipeline.get("notify_mode") or default_notify)
            stage = str(pipeline.get("stage") or self._lifecycle)
            if self._lifecycle in ("completed", "failed", "cancelled") and stage not in (
                "completed",
                "failed",
                "cancelled",
            ):
                stage = self._lifecycle

            return {
                "lifecycle": self._lifecycle,
                "exit_code": self._exit_code,
                "mode": mode,
                "user_profile": user_profile,
                "profile_display": profile_display,
                "notify_mode": notify_mode,
                "stage": stage,
                "stage_label": str(pipeline.get("stage_label") or stage.replace("_", " ").title()),
                "detail": str(pipeline.get("detail") or ""),
                "notebook_title": str(pipeline.get("notebook_title") or ""),
                "notebook_url": str(pipeline.get("notebook_url") or ""),
                "public_url": str(pipeline.get("public_url") or ""),
                "local_url": str(pipeline.get("local_url") or ""),
                "link_delay_seconds": float(pipeline.get("link_delay_seconds") or 0.0),
                "selection_link_sent": pipeline.get("selection_link_sent"),
                "selection_link_info": str(pipeline.get("selection_link_info") or ""),
                "topics": list(pipeline.get("topics") or []),
                "chosen_topic_ids": list(pipeline.get("chosen_topic_ids") or []),
                "source_summary": str(pipeline.get("source_summary") or ""),
                "audio_status": str(pipeline.get("audio_status") or ""),
                "whatsapp_status": str(pipeline.get("whatsapp_status") or ""),
                "error": str(pipeline.get("error") or ""),
                "log_file": str(self.log_file_path),
                "started_at": self._started_at,
                "finished_at": self._finished_at,
                "auto_shutdown": self.auto_shutdown,
                "auto_shutdown_cancelled": self._auto_shutdown_cancelled,
                "shutdown_remaining_seconds": shutdown_remaining,
                "server_stopping": self._server_stopping,
                "log_count": self._next_seq,
            }

    def get_logs(self, *, since: int = 0) -> dict[str, Any]:
        with self._lock:
            entries = [entry for entry in self._logs if entry["seq"] >= since]
            return {
                "entries": entries,
                "next_seq": self._next_seq,
                "lifecycle": self._lifecycle,
                "log_file": str(self.log_file_path),
                "server_stopping": self._server_stopping,
            }

    def keep_open(self) -> None:
        with self._lock:
            self._auto_shutdown_cancelled = True
            self._shutdown_at_epoch = None
        self._append_log_line("[dashboard] Auto-shutdown cancelled by user (server will stay open).")

    def mark_server_stopping(self) -> None:
        with self._lock:
            self._server_stopping = True

    def stop_run(self) -> bool:
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                return False
            self._stop_requested = True
        self._append_log_line("[dashboard] Stop requested by user; terminating run...")
        try:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        except Exception:
            pass
        _cleanup_selector_containers()
        return True

    def cleanup(self) -> None:
        self.stop_run()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=3.0)
        with self._lock:
            if self._log_fh is not None:
                try:
                    self._log_fh.close()
                except Exception:
                    pass
                self._log_fh = None
        try:
            self._temp_dir.cleanup()
        except Exception:
            pass


_DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NotebookLM Digest Podcast Dashboard</title>
<style>
  :root {
    --bg: #f1f5f9;
    --surface: #ffffff;
    --text: #0f172a;
    --muted: #64748b;
    --border: #e2e8f0;
    --accent: #2563eb;
    --accent-soft: #eff6ff;
    --ok: #16a34a;
    --ok-soft: #dcfce7;
    --warn: #d97706;
    --warn-soft: #fef3c7;
    --err: #dc2626;
    --err-soft: #fee2e2;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  header {
    background: #0f172a; color: #f8fafc; padding: 14px 20px; position: sticky; top: 0; z-index: 20;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.18);
  }
  .header-inner {
    max-width: 1100px; margin: 0 auto; display: flex; flex-wrap: wrap;
    align-items: center; justify-content: space-between; gap: 12px;
  }
  .brand { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .brand h1 { font-size: 18px; margin: 0; font-weight: 700; }
  .pill {
    font-size: 12px; font-weight: 700; padding: 3px 10px; border-radius: 999px;
    background: #1e293b; color: #cbd5e1; border: 1px solid #334155;
  }
  .pill.running { background: #1d4ed8; color: #fff; border-color: #3b82f6; }
  .pill.completed { background: #15803d; color: #fff; border-color: #22c55e; }
  .pill.failed { background: #b91c1c; color: #fff; border-color: #ef4444; }
  .pill.cancelled { background: #475569; color: #fff; }
  .actions { display: flex; gap: 8px; flex-wrap: wrap; }
  button {
    font-family: inherit; cursor: pointer; border-radius: 8px; font-weight: 600;
    padding: 7px 13px; font-size: 13px; border: 1px solid transparent; transition: opacity .15s;
  }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-danger { background: #dc2626; color: #fff; }
  .btn-secondary { background: #334155; color: #f8fafc; border-color: #475569; }
  .btn-primary { background: var(--accent); color: #fff; }
  .btn-light { background: #fff; color: var(--text); border-color: var(--border); }
  .tabs {
    max-width: 1100px; margin: 16px auto 0; padding: 0 18px; display: flex; gap: 8px;
  }
  .tab-btn {
    padding: 10px 18px; border-radius: 10px 10px 0 0; background: #e2e8f0; color: #334155;
    border: 1px solid var(--border); border-bottom: none; font-size: 14px;
  }
  .tab-btn.active { background: var(--surface); color: var(--text); font-weight: 700; }
  main {
    max-width: 1100px; margin: 0 auto 36px; padding: 0 18px;
  }
  .panel {
    background: var(--surface); border: 1px solid var(--border); border-radius: 0 12px 12px 12px;
    padding: 20px; box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04); display: none;
  }
  .panel.active { display: block; }
  .banner {
    display: none; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
    padding: 12px 16px; border-radius: 10px; margin-bottom: 16px; font-size: 14px; font-weight: 500;
  }
  .banner.show { display: flex; }
  .banner-countdown { background: var(--warn-soft); border: 1px solid #fcd34d; color: #92400e; }
  .banner-stopped { background: #e2e8f0; border: 1px solid #cbd5e1; color: #334155; }
  .banner-error { background: var(--err-soft); border: 1px solid #fca5a5; color: #991b1b; }
  .stepper {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(105px, 1fr)); gap: 8px;
    margin-bottom: 18px;
  }
  .step {
    padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border); background: #f8fafc;
    font-size: 12px; font-weight: 600; color: var(--muted); text-align: center;
  }
  .step.done { background: var(--ok-soft); border-color: #86efac; color: #166534; }
  .step.active { background: var(--accent-soft); border-color: #93c5fd; color: #1d4ed8; }
  .step.failed { background: var(--err-soft); border-color: #fca5a5; color: #991b1b; }
  .cards {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 14px;
    margin-bottom: 20px;
  }
  .card {
    border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; background: #fafcff;
  }
  .card h3 { margin: 0 0 8px; font-size: 14px; color: #334155; text-transform: uppercase; letter-spacing: .04em; }
  .kv { font-size: 13.5px; margin: 5px 0; word-break: break-word; }
  .kv strong { color: #1e293b; }
  .link-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-top: 6px; }
  a { color: var(--accent); text-decoration: none; font-weight: 600; }
  a:hover { text-decoration: underline; }
  .cat-title {
    margin: 18px 0 8px; font-size: 15px; font-weight: 700; color: #1e293b;
    border-bottom: 1px solid var(--border); padding-bottom: 4px;
  }
  .topic-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 10px; }
  .topic-item {
    border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px; background: #fff;
  }
  .topic-item.chosen { border-color: #22c55e; background: #f0fdf4; }
  .topic-badges { display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 5px; }
  .badge { font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 999px; background: #e2e8f0; color: #334155; }
  .badge-digest { background: #fef3c7; color: #92400e; }
  .badge-chosen { background: #dcfce7; color: #166534; }
  .topic-name { font-weight: 700; font-size: 14px; margin-bottom: 3px; }
  .topic-ru { font-size: 13px; color: #475569; }
  .log-controls {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; margin-bottom: 10px;
  }
  .log-controls-left { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; flex: 1; }
  .log-filter {
    padding: 7px 11px; border: 1px solid var(--border); border-radius: 8px; font-size: 13px;
    min-width: 220px; flex: 1; max-width: 360px;
  }
  .log-box {
    background: #0b1120; color: #e2e8f0; border-radius: 10px; padding: 14px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px;
    line-height: 1.48; height: 540px; overflow-y: auto; white-space: pre-wrap; word-break: break-word;
  }
  .log-line-ts { color: #64748b; user-select: none; margin-right: 8px; }
  .log-line.err { color: #fca5a5; }
  .log-line.ok { color: #86efac; }
  .muted { color: var(--muted); font-size: 13px; }
</style>
</head>
<body>
<header>
  <div class="header-inner">
    <div class="brand">
      <h1>NotebookLM Digest Podcast</h1>
      <span id="profile-pill" class="pill">Profile: ...</span>
      <span id="mode-pill" class="pill">Mode: ...</span>
      <span id="status-pill" class="pill running">Starting...</span>
    </div>
    <div class="actions">
      <button id="stop-btn" class="btn-danger" type="button" onclick="stopRun()">Stop Run</button>
      <button id="shutdown-btn" class="btn-secondary" type="button" onclick="shutdownServer()">Shut Down</button>
    </div>
  </div>
</header>

<div class="tabs">
  <button id="tab-btn-run" class="tab-btn active" type="button" onclick="switchTab('run')">Run &amp; Topics</button>
  <button id="tab-btn-logs" class="tab-btn" type="button" onclick="switchTab('logs')">Console Logs (<span id="log-count">0</span>)</button>
</div>

<main>
  <div id="panel-run" class="panel active">
    <div id="stopped-banner" class="banner banner-stopped">
      <span><strong>Server stopped.</strong> The saved console log remains on disk in the <code>logs</code> folder.</span>
    </div>
    <div id="countdown-banner" class="banner banner-countdown">
      <span id="countdown-text">Run finished. Auto-closing server soon...</span>
      <div class="actions">
        <button class="btn-primary" type="button" onclick="keepOpen()">Keep Open</button>
        <button class="btn-light" type="button" onclick="shutdownServer()">Shut Down Now</button>
      </div>
    </div>
    <div id="error-banner" class="banner banner-error">
      <span id="error-text"></span>
    </div>

    <div id="stepper" class="stepper"></div>

    <div class="cards">
      <div class="card">
        <h3>Run Overview</h3>
        <div class="kv"><strong>Title:</strong> <span id="notebook-title">—</span></div>
        <div class="kv"><strong>Current Step:</strong> <span id="stage-detail">—</span></div>
        <div class="kv"><strong>Sources:</strong> <span id="source-summary">—</span></div>
        <div class="kv"><strong>Saved Log:</strong> <code id="log-file-path">—</code></div>
      </div>

      <div class="card">
        <h3>Topic Selection Link</h3>
        <div class="kv"><strong>Public URL:</strong> <span id="public-url-box">—</span></div>
        <div class="kv"><strong>Local URL:</strong> <span id="local-url-box">—</span></div>
        <div class="kv"><strong>Selection Alert:</strong> <span id="select-wa-status">—</span></div>
      </div>

      <div class="card">
        <h3>NotebookLM &amp; Final Notification</h3>
        <div class="kv"><strong>Notebook Link:</strong> <span id="notebook-url-box">Waiting for notebook creation...</span></div>
        <div class="kv"><strong>Audio Overview:</strong> <span id="audio-status">—</span></div>
        <div class="kv"><strong>Final Notification:</strong> <span id="final-wa-status">Pending completion</span></div>
      </div>
    </div>

    <div id="topics-section">
      <h2 style="font-size:16px;margin:0 0 6px;">Topics (<span id="topics-count">0</span>)</h2>
      <div id="topics-container" class="muted">Topics will appear here once grouped or parsed.</div>
    </div>
  </div>

  <div id="panel-logs" class="panel">
    <div class="log-controls">
      <div class="log-controls-left">
        <input id="log-filter" class="log-filter" type="search" placeholder="Filter log lines..." oninput="renderLogs()" />
        <label style="font-size:13px;display:flex;align-items:center;gap:5px;cursor:pointer;">
          <input id="autoscroll-cb" type="checkbox" checked /> Auto-scroll
        </label>
      </div>
      <div class="actions">
        <button class="btn-light" type="button" onclick="copyAllLogs()">Copy Logs</button>
      </div>
    </div>
    <div class="muted" style="margin-bottom:8px;">Streaming &amp; saving to: <code id="log-file-path-2">—</code></div>
    <div id="log-box" class="log-box">Waiting for output...</div>
  </div>
</main>

<script>
const STEPS = [
  ['reading_input', 'Input'],
  ['scraping_gnews', 'Google News'],
  ['grouping_topics', 'Topics'],
  ['waiting_selection', 'Selection'],
  ['matching_reddit', 'Reddit'],
  ['routing_sources', 'Sources'],
  ['generating_audio', 'Audio'],
  ['completed', 'Done']
];

const STAGE_ORDER = {
  starting: 0, reading_input: 0, scraping_gnews: 1, grouping_topics: 2,
  waiting_selection: 3, matching_reddit: 4, routing_sources: 5,
  publishing_notebooklm: 5, generating_audio: 6, notifying_done: 7, completed: 7
};

let allLogs = [];
let nextSeq = 0;
let lastLifecycle = 'running';
let serverStopped = false;
let pollTimer = null;

function esc(s) {
  return String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function switchTab(name) {
  document.getElementById('panel-run').classList.toggle('active', name === 'run');
  document.getElementById('panel-logs').classList.toggle('active', name === 'logs');
  document.getElementById('tab-btn-run').classList.toggle('active', name === 'run');
  document.getElementById('tab-btn-logs').classList.toggle('active', name === 'logs');
  if (name === 'logs') renderLogs(true);
}

function renderStepper(st) {
  const curIdx = STAGE_ORDER[st.stage] ?? 0;
  const isErr = st.lifecycle === 'failed' || st.stage === 'failed';
  const html = STEPS.map(([key, label], idx) => {
    let cls = 'step';
    if (st.lifecycle === 'completed' || idx < curIdx) cls += ' done';
    else if (idx === curIdx) cls += (isErr ? ' failed' : ' active');
    return `<div class="${cls}">${esc(label)}</div>`;
  }).join('');
  document.getElementById('stepper').innerHTML = html;
}

function renderTopics(topics, chosenIds) {
  const chosenSet = new Set(chosenIds || []);
  document.getElementById('topics-count').textContent = String((topics || []).length);
  const container = document.getElementById('topics-container');
  if (!topics || topics.length === 0) {
    container.innerHTML = '<div class="muted">No grouped topics recorded for this stage yet.</div>';
    return;
  }
  const byCat = new Map();
  topics.forEach(t => {
    const cat = t.category || 'Other';
    if (!byCat.has(cat)) byCat.set(cat, []);
    byCat.get(cat).push(t);
  });
  let html = '';
  for (const [cat, items] of byCat.entries()) {
    html += `<div class="cat-title">${esc(cat)} (${items.length})</div><div class="topic-grid">`;
    for (const t of items) {
      const isChosen = chosenSet.has(t.topic_id);
      const digestBadge = t.from_clipboard ? '<span class="badge badge-digest">★ From Digest</span>' : '';
      const chosenBadge = isChosen ? '<span class="badge badge-chosen">✓ Selected</span>' : '';
      const countBadge = `<span class="badge">${t.article_count || 0} src</span>`;
      const ruSub = (t.title_ru && t.title_ru !== t.title) ? `<div class="topic-ru">${esc(t.title_ru)}</div>` : '';
      html += `
        <div class="topic-item ${isChosen ? 'chosen' : ''}">
          <div class="topic-badges">${digestBadge}${chosenBadge}${countBadge}</div>
          <div class="topic-name">${esc(t.title)}</div>
          ${ruSub}
        </div>`;
    }
    html += '</div>';
  }
  container.innerHTML = html;
}

function applyStatus(st) {
  lastLifecycle = st.lifecycle;
  document.getElementById('profile-pill').textContent = `Profile: ${st.profile_display || st.user_profile || 'Default'}`;
  document.getElementById('mode-pill').textContent = `Mode: ${st.mode || 'normal'}`;
  const sp = document.getElementById('status-pill');
  sp.className = `pill ${st.lifecycle}`;
  sp.textContent = st.stage_label || st.lifecycle;

  const isRunning = st.lifecycle === 'running' || st.lifecycle === 'starting';
  document.getElementById('stop-btn').disabled = !isRunning;

  document.getElementById('notebook-title').textContent = st.notebook_title || '—';
  document.getElementById('stage-detail').textContent = st.detail || st.stage_label || '—';
  document.getElementById('source-summary').textContent = st.source_summary || '—';
  document.getElementById('log-file-path').textContent = st.log_file || '—';
  document.getElementById('log-file-path-2').textContent = st.log_file || '—';
  document.getElementById('log-count').textContent = String(st.log_count || allLogs.length);

  const pubBox = document.getElementById('public-url-box');
  if (st.public_url) {
    pubBox.innerHTML = `<a href="${esc(st.public_url)}" target="_blank" rel="noopener">${esc(st.public_url)}</a> ` +
      `<button class="btn-light" type="button" style="padding:2px 8px;font-size:12px;" onclick="copyText('${esc(st.public_url)}')">Copy</button>`;
  } else {
    pubBox.textContent = '—';
  }
  const locBox = document.getElementById('local-url-box');
  locBox.innerHTML = st.local_url ? `<a href="${esc(st.local_url)}" target="_blank" rel="noopener">${esc(st.local_url)}</a>` : '—';

  if (st.selection_link_sent === true) {
    document.getElementById('select-wa-status').textContent = `Sent (${st.selection_link_info || 'OK'})`;
  } else if (st.selection_link_sent === false) {
    document.getElementById('select-wa-status').textContent = `Warning: ${st.selection_link_info || 'failed'}`;
  } else if (st.public_url && st.link_delay_seconds > 0 && !(st.chosen_topic_ids || []).length) {
    document.getElementById('select-wa-status').textContent = `Waiting ${Math.round(st.link_delay_seconds)}s for Cloudflare DNS before sending WhatsApp link...`;
  } else {
    document.getElementById('select-wa-status').textContent = '—';
  }

  const nbBox = document.getElementById('notebook-url-box');
  nbBox.innerHTML = st.notebook_url
    ? `<a href="${esc(st.notebook_url)}" target="_blank" rel="noopener">${esc(st.notebook_url)}</a>`
    : 'Waiting for notebook creation...';
  document.getElementById('audio-status').textContent = st.audio_status || '—';
  document.getElementById('final-wa-status').textContent = st.whatsapp_status || (st.lifecycle === 'completed' ? 'Skipped / Disabled' : 'Pending completion');

  const errBanner = document.getElementById('error-banner');
  if (st.error) {
    document.getElementById('error-text').textContent = st.error;
    errBanner.classList.add('show');
  } else {
    errBanner.classList.remove('show');
  }

  const cdBanner = document.getElementById('countdown-banner');
  if (!isRunning && st.auto_shutdown && !st.auto_shutdown_cancelled && st.shutdown_remaining_seconds !== null && !st.server_stopping) {
    const secs = Math.max(0, Math.ceil(st.shutdown_remaining_seconds));
    document.getElementById('countdown-text').textContent = `Run finished (${st.lifecycle}). Auto-closing server in ${secs}s...`;
    cdBanner.classList.add('show');
  } else {
    cdBanner.classList.remove('show');
  }

  if (st.server_stopping) showServerStopped();
  renderStepper(st);
  renderTopics(st.topics, st.chosen_topic_ids);
}

function renderLogs(forceScroll = false) {
  const box = document.getElementById('log-box');
  const q = (document.getElementById('log-filter').value || '').trim().toLowerCase();
  const autoScroll = document.getElementById('autoscroll-cb').checked;
  const nearBottom = (box.scrollHeight - box.scrollTop - box.clientHeight) < 60;
  const filtered = q ? allLogs.filter(x => x.line.toLowerCase().includes(q)) : allLogs;
  if (filtered.length === 0) {
    box.textContent = allLogs.length === 0 ? 'Waiting for output...' : 'No log lines match filter.';
    return;
  }
  box.innerHTML = filtered.map(x => {
    const lower = x.line.toLowerCase();
    const cls = (lower.includes('error') || lower.includes('failed') || lower.includes('traceback')) ? 'err'
              : (lower.includes('ready') || lower.includes('completed!') ? 'ok' : '');
    return `<div class="log-line ${cls}"><span class="log-line-ts">${esc(x.ts)}</span>${esc(x.line)}</div>`;
  }).join('');
  if (autoScroll && (forceScroll || nearBottom)) {
    box.scrollTop = box.scrollHeight;
  }
}

function showServerStopped() {
  if (serverStopped) return;
  serverStopped = true;
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
  document.getElementById('countdown-banner').classList.remove('show');
  document.getElementById('stopped-banner').classList.add('show');
  document.getElementById('stop-btn').disabled = true;
  document.getElementById('shutdown-btn').disabled = true;
}

async function pollOnce() {
  if (serverStopped) return;
  try {
    const [stResp, logResp] = await Promise.all([
      fetch('/api/status', { cache: 'no-store' }),
      fetch(`/api/logs?since=${nextSeq}`, { cache: 'no-store' })
    ]);
    if (!stResp.ok || !logResp.ok) throw new Error('HTTP error');
    const st = await stResp.json();
    const lg = await logResp.json();
    if (Array.isArray(lg.entries) && lg.entries.length > 0) {
      allLogs.push(...lg.entries);
      nextSeq = lg.next_seq;
      renderLogs();
    }
    applyStatus(st);
  } catch (e) {
    if (lastLifecycle !== 'running' && lastLifecycle !== 'starting') {
      showServerStopped();
    }
  }
}

async function stopRun() {
  await fetch('/api/stop', { method: 'POST' });
  await pollOnce();
}
async function keepOpen() {
  await fetch('/api/keep-open', { method: 'POST' });
  await pollOnce();
}
async function shutdownServer() {
  try { await fetch('/api/shutdown', { method: 'POST' }); } catch (e) {}
  showServerStopped();
}
function copyText(text) {
  navigator.clipboard.writeText(text).catch(() => {});
}
function copyAllLogs() {
  copyText(allLogs.map(x => `[${x.ts}] ${x.line}`).join('\n'));
}

pollOnce();
pollTimer = setInterval(pollOnce, 500);
</script>
</body>
</html>
"""


class LocalDashboardServer:
    """HTTP server bound strictly to 127.0.0.1 serving the run dashboard and live log APIs."""

    def __init__(
        self,
        run_manager: RunManager,
        *,
        host: str = "127.0.0.1",
        port: int = DEFAULT_DASHBOARD_PORT,
        on_shutdown: Callable[[], None] | None = None,
    ) -> None:
        self.run_manager = run_manager
        self.host = host
        self.requested_port = int(port)
        self.on_shutdown = on_shutdown
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        if self._httpd is None:
            raise RuntimeError("LocalDashboardServer is not started.")
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def start(self) -> None:
        if self._httpd is not None:
            return
        dash_server = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self._send_bytes(status, "application/json; charset=utf-8", body)

            def do_GET(self) -> None:  # noqa: N802
                parsed_url = urlparse(self.path)
                path = parsed_url.path
                if path == "/":
                    self._send_bytes(200, "text/html; charset=utf-8", _DASHBOARD_HTML.encode("utf-8"))
                    return
                if path == "/api/health":
                    self._send_json(200, {"ok": True, "app": "notebooklm-digest-dashboard"})
                    return
                if path == "/api/status":
                    self._send_json(200, dash_server.run_manager.get_status())
                    return
                if path == "/api/logs":
                    qs = parse_qs(parsed_url.query)
                    try:
                        since = max(0, int((qs.get("since") or ["0"])[0]))
                    except ValueError:
                        since = 0
                    self._send_json(200, dash_server.run_manager.get_logs(since=since))
                    return
                self._send_json(404, {"ok": False, "error": "Not Found"})

            def do_POST(self) -> None:  # noqa: N802
                path = urlparse(self.path).path
                if path == "/api/stop":
                    stopped = dash_server.run_manager.stop_run()
                    self._send_json(200, {"ok": True, "stopped": stopped})
                    return
                if path == "/api/keep-open":
                    dash_server.run_manager.keep_open()
                    self._send_json(200, {"ok": True})
                    return
                if path == "/api/shutdown":
                    dash_server.run_manager.mark_server_stopping()
                    self._send_json(200, {"ok": True})
                    if dash_server.on_shutdown is not None:
                        threading.Timer(0.2, dash_server.on_shutdown).start()
                    return
                self._send_json(404, {"ok": False, "error": "Not Found"})

        try:
            self._httpd = ThreadingHTTPServer((self.host, self.requested_port), _Handler)
        except OSError:
            self._httpd = ThreadingHTTPServer((self.host, 0), _Handler)

        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="LocalDashboardServer",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            except Exception:
                pass
            try:
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def build_dashboard_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Launch the NotebookLM Digest Podcast localhost dashboard server in the background, "
            "open the browser UI, stream/save console logs, and forward pipeline options to digest_to_podcast.py."
        )
    )
    parser.add_argument(
        "--dashboard-port",
        type=int,
        default=DEFAULT_DASHBOARD_PORT,
        help=f"Localhost port for the dashboard UI (default: {DEFAULT_DASHBOARD_PORT}, auto-fallback if busy).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the dashboard URL in the default browser.",
    )
    parser.add_argument(
        "--shutdown-delay",
        type=float,
        default=DEFAULT_SHUTDOWN_DELAY,
        help=f"Seconds after successful completion before auto-closing the server (default: {int(DEFAULT_SHUTDOWN_DELAY)}).",
    )
    parser.add_argument(
        "--error-shutdown-delay",
        type=float,
        default=DEFAULT_ERROR_SHUTDOWN_DELAY,
        help=f"Seconds after a failed/cancelled run before auto-closing the server (default: {int(DEFAULT_ERROR_SHUTDOWN_DELAY)}).",
    )
    parser.add_argument(
        "--no-auto-shutdown",
        action="store_true",
        help="Keep the dashboard server running indefinitely after completion until Shut Down is clicked.",
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=DEFAULT_LOGS_DIR,
        help=f"Directory where timestamped run_*.log files are saved (default: {DEFAULT_LOGS_DIR}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_dashboard_arg_parser()
    dash_args, pipeline_args = parser.parse_known_args(argv)

    shutdown_event = threading.Event()
    manager = RunManager(
        script_args=pipeline_args,
        logs_dir=dash_args.logs_dir,
        shutdown_delay=dash_args.shutdown_delay,
        error_shutdown_delay=dash_args.error_shutdown_delay,
        auto_shutdown=not dash_args.no_auto_shutdown,
        on_shutdown_request=shutdown_event.set,
    )
    server = LocalDashboardServer(
        manager,
        port=dash_args.dashboard_port,
        on_shutdown=shutdown_event.set,
    )

    try:
        server.start()
        if not dash_args.no_browser:
            try:
                webbrowser.open(server.url)
            except Exception:
                pass
        manager.start()

        while not shutdown_event.is_set():
            shutdown_event.wait(timeout=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        manager.cleanup()

    status = manager.get_status()
    return 0 if status.get("exit_code") in (0, None) else int(status["exit_code"])


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        try:
            DEFAULT_LOGS_DIR.mkdir(parents=True, exist_ok=True)
            (DEFAULT_LOGS_DIR / "server_error.log").write_text(
                f"[{dt.datetime.now().isoformat()}]\n{traceback.format_exc()}",
                encoding="utf-8",
            )
        except Exception:
            pass
        raise
