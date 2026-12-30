"""PySide6 / Qt desktop studio entry point for TerraExplorer."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from terraexplorer.config import WorldConfig, WorldScale


def _windows_colorref(color: str) -> int:
    """Convert ``#RRGGBB`` to the COLORREF byte order used by Windows DWM."""

    red, green, blue = (int(color[index : index + 2], 16) for index in (1, 3, 5))
    return red | (green << 8) | (blue << 16)


def _require_pyside6() -> None:
    try:
        import PySide6  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "TerraExplorer Desktop Studio requires PySide6.\n"
            "Install the desktop extra with:\n"
            '  python -m pip install -e ".[gui]"\n'
            "or:\n"
            "  python -m pip install PySide6-Essentials"
        ) from exc


def _run_smoke_test(app, window, output_dir: Path) -> int:
    """Automated packaged-EXE launch / generate / export / close verification."""

    from PySide6 import QtCore

    output_dir.mkdir(parents=True, exist_ok=True)
    result_code = [1]

    def on_done(_world) -> None:
        try:
            png = window.export_png_to(output_dir / "smoke.png")
            npz = window.export_npz_to(output_dir / "smoke.npz")
            jsn = window.export_json_to(output_dir / "smoke.json")
            if png.stat().st_size > 0 and npz.stat().st_size > 0 and jsn.stat().st_size > 0:
                result_code[0] = 0
        finally:
            window.close()
            app.quit()

    def on_fail(_msg: str) -> None:
        result_code[0] = 2
        window.close()
        app.quit()

    window.generation_finished.connect(on_done)
    window.generation_failed.connect(on_fail)
    window.generate(WorldConfig(seed="packaged-smoke", scale=WorldScale.PREVIEW))
    QtCore.QTimer.singleShot(30_000, app.quit)
    app.exec()
    return result_code[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="terraexplorer-gui",
        description="Launch the TerraExplorer PySide6 desktop world-generation studio.",
    )
    parser.add_argument(
        "--scale",
        choices=[item.value for item in WorldScale],
        default=WorldScale.SMALL.value,
        help="Initial world scale selected in the studio.",
    )
    parser.add_argument(
        "--theme",
        choices=("dark", "light"),
        default="dark",
        help="Initial studio color theme.",
    )
    parser.add_argument(
        "--no-auto-generate",
        action="store_true",
        help="Start with an empty canvas instead of immediately forging the default seed.",
    )
    parser.add_argument(
        "--smoke-test",
        type=Path,
        default=None,
        help="Run a headless launch/generate/export/close smoke check into the given directory.",
    )
    args = parser.parse_args(argv)

    if args.smoke_test is not None and "QT_QPA_PLATFORM" not in os.environ:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    _require_pyside6()
    from terraexplorer.ui.theme import ThemeMode, configure_offscreen_fonts

    configure_offscreen_fonts()
    from PySide6 import QtCore, QtWidgets

    from terraexplorer.ui.window import TerraExplorerWindow

    QtCore.QCoreApplication.setApplicationName("TerraExplorer")
    QtCore.QCoreApplication.setOrganizationName("TerraExplorer")

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv[:1])

    window = TerraExplorerWindow(
        auto_generate=not args.no_auto_generate and args.smoke_test is None,
        initial_scale=WorldScale(args.scale),
        theme=ThemeMode(args.theme),
    )

    if args.smoke_test is not None:
        window.show()
        return _run_smoke_test(app, window, args.smoke_test)

    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
