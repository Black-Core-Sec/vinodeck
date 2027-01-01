"""Application entry point for VinoDeck."""
from __future__ import annotations

import argparse
import os
import signal
import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from . import APP_ID, APP_NAME, __version__
from .i18n import set_language, tr
from .main_window import MainWindow
from .resources import find_asset
from .theme import load_fonts
from .config import Settings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vinodeck", description=f"{APP_NAME} — a desktop GUI for OpenVINO Model "
                                                                   "Server in Docker.")
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {__version__}")
    parser.add_argument("--page", choices=("server", "catalog", "library", "converter", "playground", "settings"),
                        help="page to open on start")
    parser.add_argument("--debug", action="store_true", help="print console messages to stderr")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "1")
    app = QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(APP_NAME)
    app.setApplicationVersion(__version__)
    app.setOrganizationName("VinoDeck")
    app.setDesktopFileName(APP_ID)
    app.setStyle("Fusion")

    settings = Settings.load()
    set_language(settings.language)

    icon_path = find_asset("vinodeck.png")
    if icon_path:
        from PySide6.QtGui import QIcon

        app.setWindowIcon(QIcon(str(icon_path)))
    load_fonts(app)

    window = MainWindow(settings)
    if args.page:
        window.show_page(args.page)
    if args.debug:
        window.log_message.connect(lambda text, level: print(f"[{level}] {text}", file=sys.stderr))

    # Let Ctrl+C in a terminal close the app cleanly.
    signal.signal(signal.SIGINT, lambda *_: window.close())
    timer = QTimer()
    timer.start(300)
    timer.timeout.connect(lambda: None)

    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
