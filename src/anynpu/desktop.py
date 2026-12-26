"""Desktop launcher for the AnyNPU web console.

Starts the loopback web console in a background thread, opens it in the
default browser and (when tkinter is available) shows a small control window
with the local URL, an "open in browser" button and a quit button. It is used
by the packaged desktop apps (``.dmg``, ``.exe`` and Linux tarball) and can
also be run directly with ``anynpu-desktop``.
"""

from __future__ import annotations

import argparse
import threading
import time
import webbrowser
from typing import Optional, Sequence

from . import __version__
from .web import DEFAULT_WEB_HOST, DEFAULT_WEB_PORT, create_web_server


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anynpu-desktop",
        description="Start the local AnyNPU console and open it in the browser.",
    )
    parser.add_argument("--host", default=DEFAULT_WEB_HOST, help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=DEFAULT_WEB_PORT, help="Bind port (default: 8766; 0 picks a free port).")
    parser.add_argument("--model", default=None, help="Default local model directory for generation.")
    parser.add_argument(
        "--benchmarks-dir",
        default=None,
        help="Directory holding benchmark JSON files (default: auto-detect).",
    )
    parser.add_argument(
        "--models-dir",
        action="append",
        default=[],
        metavar="PATH",
        help="Directory to scan for local model folders (repeatable; default: ./models, ~/models, ~/.anynpu/models and the Hugging Face cache).",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not open the default browser.")
    parser.add_argument("--no-window", action="store_true", help="Do not show the tkinter control window.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-request web server log lines.")
    parser.add_argument("--version", action="version", version=f"AnyNPU {__version__}")
    return parser


def _open_browser(url: str) -> None:
    try:
        webbrowser.open(url, new=2)
    except Exception:
        pass


def _display_host(host: str) -> str:
    if host in ("0.0.0.0", "::", ""):
        return "127.0.0.1"
    return host


def _start_server(
    host: str,
    port: int,
    model: Optional[str],
    benchmarks_dir: Optional[str],
    models_dirs: Optional[Sequence[str]],
    quiet: bool,
):
    try:
        return create_web_server(
            host=host,
            port=port,
            model=model,
            benchmarks_dir=benchmarks_dir,
            models_dirs=models_dirs,
            quiet=quiet,
        )
    except OSError:
        if port == 0:
            raise
        # The default port is already taken: fall back to a free one so the
        # desktop app still opens instead of failing.
        return create_web_server(
            host=host,
            port=0,
            model=model,
            benchmarks_dir=benchmarks_dir,
            models_dirs=models_dirs,
            quiet=quiet,
        )


def _show_window(root, url: str, stop) -> None:
    import tkinter as tk

    root.title("AnyNPU Console")
    root.geometry("600x300")
    root.minsize(480, 260)
    root.configure(bg="#120f1a")

    def close() -> None:
        try:
            stop()
        finally:
            try:
                root.destroy()
            except Exception:
                pass

    root.protocol("WM_DELETE_WINDOW", close)

    outer = tk.Frame(root, bg="#120f1a", padx=28, pady=24)
    outer.pack(fill="both", expand=True)

    tk.Label(
        outer,
        text="anynpu console",
        bg="#120f1a",
        fg="#f4effc",
        font=("Helvetica", 24),
        anchor="w",
    ).pack(fill="x")
    tk.Label(
        outer,
        text="Benchmarks, local model generation and backend status on this machine.",
        bg="#120f1a",
        fg="#b9aecb",
        font=("Helvetica", 12),
        anchor="w",
        justify="left",
        wraplength=520,
    ).pack(fill="x", pady=(6, 18))

    url_var = tk.StringVar(value=url)
    url_entry = tk.Entry(
        outer,
        textvariable=url_var,
        bg="#1d1729",
        fg="#f4effc",
        insertbackground="#f0b35e",
        relief="flat",
        font=("Courier", 12),
    )
    url_entry.pack(fill="x", ipady=8)
    url_entry.configure(state="readonly")

    status_var = tk.StringVar(value="Local server running. This window stays open while the console is served.")
    tk.Label(
        outer,
        textvariable=status_var,
        bg="#120f1a",
        fg="#b9aecb",
        font=("Helvetica", 11),
        anchor="w",
        justify="left",
        wraplength=520,
    ).pack(fill="x", pady=(10, 16))

    buttons = tk.Frame(outer, bg="#120f1a")
    buttons.pack(fill="x")

    def open_in_browser() -> None:
        _open_browser(url_var.get())

    def copy_url() -> None:
        try:
            root.clipboard_clear()
            root.clipboard_append(url_var.get())
            status_var.set("URL copied to clipboard.")
        except Exception:
            status_var.set("Could not copy URL.")

    def make_button(text: str, command, primary: bool = False):
        return tk.Button(
            buttons,
            text=text,
            command=command,
            bg="#f0b35e" if primary else "#2a2238",
            fg="#1a1424" if primary else "#f4effc",
            activebackground="#e5a850" if primary else "#352b46",
            activeforeground="#1a1424" if primary else "#f4effc",
            relief="flat",
            padx=16,
            pady=8,
            font=("Helvetica", 12),
            cursor="hand2",
        )

    make_button("Open in browser", open_in_browser, primary=True).pack(side="left")
    make_button("Copy URL", copy_url).pack(side="left", padx=(10, 0))
    make_button("Quit", close).pack(side="right")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    server = _start_server(
        args.host,
        args.port,
        args.model,
        args.benchmarks_dir,
        args.models_dir,
        args.quiet,
    )
    host, port = server.server_address[0], server.server_address[1]
    url = f"http://{_display_host(host)}:{port}"

    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.25},
        daemon=True,
        name="anynpu-web",
    )
    thread.start()
    print(f"AnyNPU console {__version__} listening on {url}", flush=True)

    if not args.no_browser:
        opener = threading.Timer(0.2, _open_browser, args=(url,))
        opener.daemon = True
        opener.start()

    def stop() -> None:
        try:
            server.shutdown()
        except Exception:
            pass
        try:
            thread.join(timeout=2)
        except Exception:
            pass
        try:
            server.server_close()
        except Exception:
            pass
        try:
            server.console.close()
        except Exception:
            pass

    show_window = not args.no_window
    if show_window:
        try:
            import tkinter as tk

            root = tk.Tk()
        except Exception:
            show_window = False
            root = None
    else:
        root = None

    if show_window and root is not None:
        _show_window(root, url, stop)
        try:
            root.mainloop()
        except KeyboardInterrupt:
            pass
        finally:
            stop()
        return 0

    print("Press Ctrl+C to stop.", flush=True)
    try:
        while thread.is_alive():
            time.sleep(0.4)
    except KeyboardInterrupt:
        print("\nStopping AnyNPU console...", flush=True)
    finally:
        stop()
    return 0


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
