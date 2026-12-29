"""Native Windows 10/11 Toast notification helper using built-in WinRT APIs via PowerShell."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from typing import Any, Callable


DEFAULT_WINDOWS_APP_ID = (
    r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
)

_WINRT_TOAST_PS = (
    "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null; "
    "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null; "
    "$xml = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent("
    "[Windows.UI.Notifications.ToastTemplateType]::ToastText02); "
    "$nodes = $xml.GetElementsByTagName('text'); "
    "$nodes.Item(0).AppendChild($xml.CreateTextNode($env:NLM_TOAST_TITLE)) | Out-Null; "
    "$nodes.Item(1).AppendChild($xml.CreateTextNode($env:NLM_TOAST_BODY)) | Out-Null; "
    "$toast = [Windows.UI.Notifications.ToastNotification]::new($xml); "
    "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($env:NLM_TOAST_APP_ID).Show($toast);"
)


def send_windows_notification_sync(
    title: str,
    message: str,
    *,
    app_id: str = DEFAULT_WINDOWS_APP_ID,
    runner: Callable[..., Any] | None = None,
) -> tuple[bool, str]:
    """Display a Windows 10/11 Toast notification cleanly without external packages.

    Returns `(True, status)` on success or `(False, reason)` on error without raising.
    """
    if runner is None and sys.platform != "win32":
        return (False, "Windows notifications are only supported on Windows.")

    env = os.environ.copy()
    env["NLM_TOAST_TITLE"] = str(title or "NotebookLM Digest")[:120]
    env["NLM_TOAST_BODY"] = str(message or "")[:240]
    env["NLM_TOAST_APP_ID"] = app_id

    exec_fn = runner or subprocess.run
    kwargs: dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "env": env,
        "timeout": 10,
        "check": False,
    }
    if runner is None and sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    try:
        proc = exec_fn(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", _WINRT_TOAST_PS],
            **kwargs,
        )
        rc = getattr(proc, "returncode", 1)
        if rc == 0:
            return (True, f"Windows toast sent: {env['NLM_TOAST_TITLE']}")
        err_text = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or "").strip()
        first_line = err_text.splitlines()[0][:180] if err_text else f"exit code {rc}"
        return (False, f"Windows toast failed ({first_line})")
    except Exception as exc:
        return (False, f"Windows toast error ({type(exc).__name__}: {exc})")


async def send_windows_notification(
    title: str,
    message: str,
    *,
    app_id: str = DEFAULT_WINDOWS_APP_ID,
    runner: Callable[..., Any] | None = None,
) -> tuple[bool, str]:
    """Async wrapper displaying a Windows Toast notification in a worker thread."""
    return await asyncio.to_thread(
        send_windows_notification_sync,
        title,
        message,
        app_id=app_id,
        runner=runner,
    )
