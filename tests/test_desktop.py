"""Tests for the desktop launcher module (no window is opened)."""

from __future__ import annotations

from anynpu import desktop


def test_desktop_parser_and_display_host():
    parser = desktop._build_parser()
    args = parser.parse_args(["--no-window", "--no-browser", "--port", "0"])
    assert args.host == "127.0.0.1"
    assert args.port == 0
    assert args.no_window is True
    assert args.no_browser is True
    assert desktop._display_host("0.0.0.0") == "127.0.0.1"
    assert desktop._display_host("127.0.0.1") == "127.0.0.1"
    assert callable(desktop.main)
