"""Desktop GUI launcher for SparkLocal Offline AI."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
import tkinter as tk

from engine import get_user_data_dir

# PyInstaller --windowed sets sys.stdout/sys.stderr to None, which breaks uvicorn logging.
if sys.stdout is None or sys.stderr is None:
    try:
        log_path = get_user_data_dir() / "sparklocal.log"
        log_stream = open(log_path, "w", encoding="utf-8", buffering=1)
    except Exception:
        log_stream = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = log_stream
    if sys.stderr is None:
        sys.stderr = log_stream

import uvicorn

from app import app, app_builder_mgr, image_mgr, llama_mgr, music_mgr, voice_mgr


def is_sparklocal_running(port: int = 8765) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.0) as resp:
            return resp.status == 200
    except Exception:
        return False


def pick_port(preferred: int = 8765) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if s.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def open_app_window(url: str) -> subprocess.Popen | None:
    """Open SparkLocal in an isolated Chromium app window, or default browser."""
    candidates = [
        path
        for path in (
            os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
            os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
            os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
            os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
            shutil.which("msedge"),
            shutil.which("chrome"),
        )
        if path and os.path.exists(path)
    ]
    profile_dir = get_user_data_dir() / "browser_app"
    profile_dir.mkdir(parents=True, exist_ok=True)
    for browser in candidates:
        try:
            return subprocess.Popen(
                [
                    browser,
                    f"--user-data-dir={profile_dir}",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-features=msEdgeStartupBoost",
                    f"--app={url}",
                ]
            )
        except Exception:
            continue
    webbrowser.open(url)
    return None


def wait_for_server(url: str, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.2)
    return False


def _run_fallback_window(url: str, server: uvicorn.Server, minimized: bool = False) -> None:
    root = tk.Tk()
    root.title("SparkLocal — Server Running")
    root.geometry("410x200")
    root.resizable(False, False)
    root.configure(bg="#0b0e14")
    if minimized:
        root.iconify()

    frame = tk.Frame(root, bg="#0b0e14", padx=18, pady=16)
    frame.pack(fill="both", expand=True)

    tk.Label(
        frame,
        text="⚡ SparkLocal Server Running",
        fg="#76b900",
        bg="#0b0e14",
        font=("Segoe UI", 13, "bold"),
    ).pack(anchor="w")

    tk.Label(
        frame,
        text=f"Running 100% offline at {url}\nKeep this window minimized while using SparkLocal in your browser.\nClose it only when you want to stop the AI.",
        fg="#cbd5e1",
        bg="#0b0e14",
        justify="left",
        font=("Segoe UI", 9),
    ).pack(anchor="w", pady=(8, 14))

    btn_row = tk.Frame(frame, bg="#0b0e14")
    btn_row.pack(fill="x")

    tk.Button(
        btn_row,
        text="Open App Window",
        command=lambda: open_app_window(url),
        bg="#76b900",
        fg="#0b0e14",
        activebackground="#88d400",
        relief="flat",
        font=("Segoe UI", 9, "bold"),
        padx=14,
        pady=7,
        cursor="hand2",
    ).pack(side="left")

    def shutdown() -> None:
        server.should_exit = True
        app_builder_mgr.cancel()
        llama_mgr.stop()
        image_mgr.stop()
        music_mgr.stop()
        voice_mgr.stop()
        root.destroy()

    tk.Button(
        btn_row,
        text="Quit & Free GPU",
        command=shutdown,
        bg="#232d40",
        fg="#e6edf7",
        activebackground="#32405a",
        relief="flat",
        font=("Segoe UI", 9),
        padx=14,
        pady=7,
        cursor="hand2",
    ).pack(side="right")

    root.protocol("WM_DELETE_WINDOW", shutdown)
    root.mainloop()


def main() -> None:
    check_only = "--check" in sys.argv[1:]
    no_browser = "--no-browser" in sys.argv[1:]
    if not check_only and is_sparklocal_running(8765):
        if not no_browser:
            open_app_window("http://127.0.0.1:8765")
        sys.exit(0)

    port = pick_port(8765)
    url = f"http://127.0.0.1:{port}"

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_config=None,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)

    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    ok = wait_for_server(url)
    if check_only:
        server.should_exit = True
        app_builder_mgr.cancel()
        llama_mgr.stop()
        voice_mgr.stop()
        sys.exit(0 if ok else 1)

    app_proc = None if no_browser else open_app_window(url)
    # Keep backend alive via minimized controller window so Edge/Chrome stub exits never kill active generations.
    _run_fallback_window(url, server, minimized=(app_proc is not None or no_browser))
    server.should_exit = True
    app_builder_mgr.cancel()
    llama_mgr.stop()
    image_mgr.stop()
    music_mgr.stop()
    voice_mgr.stop()
    sys.exit(0)


if __name__ == "__main__":
    main()
