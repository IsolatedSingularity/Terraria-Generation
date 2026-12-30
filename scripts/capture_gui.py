"""Deterministic offscreen (or live) PySide6 studio capture for README and QA."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from terraexplorer.config import WorldConfig, WorldScale


def capture_studio(
    output: Path,
    *,
    width: int = 1440,
    height: int = 860,
    theme: str = "dark",
    scale: WorldScale = WorldScale.SMALL,
    seed: str = "TerraExplorer",
    landmark: str | None = None,
    zoom: float | None = None,
    offscreen: bool = True,
) -> Path:
    """Render the complete PySide6 desktop studio deterministically to ``output``."""

    if offscreen:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    from terraexplorer.ui.theme import ThemeMode, configure_offscreen_fonts

    configure_offscreen_fonts()
    from PySide6 import QtCore, QtWidgets

    from terraexplorer.ui.window import TerraExplorerWindow

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication(sys.argv[:1])

    window = TerraExplorerWindow(
        auto_generate=False,
        initial_scale=scale,
        theme=ThemeMode(theme),
    )
    window.resize(width, height)
    window.controls.seed_edit.setText(seed)
    window.show()
    app.processEvents()

    captured = [False]
    failure: list[str] = []

    def on_finished(world) -> None:
        if landmark:
            window.jump_to_landmark(landmark)
        if zoom is not None:
            window.detail_view.set_zoom(zoom)
        window._balance_minimap_height()
        app.processEvents()
        window.detail_view.refresh_subtile_detail_now()
        # Probe a live surface/ground tile so the floating HUD shows real telemetry.
        cx = world.shape[1] // 2
        surf_y = int(world.surface[cx])
        probe = window.probe_scene_point(float(cx) + 0.5, float(surf_y) + 0.5)
        window.detail_view.hud.show_probe(probe, pinned=False)
        window.detail_view._position_hud()
        app.processEvents()

        output.parent.mkdir(parents=True, exist_ok=True)
        pixmap = window.grab()
        if not pixmap.save(str(output), "PNG"):
            failure.append(f"Qt failed to write screenshot to {output}")
        else:
            captured[0] = True
        window.close()
        app.quit()

    def on_failed(message: str) -> None:
        failure.append(message)
        window.close()
        app.quit()

    window.generation_finished.connect(on_finished)
    window.generation_failed.connect(on_failed)
    window.generate(WorldConfig(seed=seed, scale=scale))
    QtCore.QTimer.singleShot(180_000, app.quit)
    app.exec()

    if failure:
        raise RuntimeError(failure[0])
    if not captured[0]:
        raise RuntimeError("Studio capture timed out before generation completed")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture TerraExplorer PySide6 studio screenshot.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs" / "media" / "gui.png",
    )
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=860)
    parser.add_argument("--theme", choices=("dark", "light"), default="dark")
    parser.add_argument(
        "--scale",
        choices=[item.value for item in WorldScale],
        default=WorldScale.SMALL.value,
    )
    parser.add_argument("--seed", default="TerraExplorer")
    parser.add_argument("--landmark", default=None)
    parser.add_argument("--zoom", type=float, default=None)
    parser.add_argument(
        "--live", action="store_true", help="Use live desktop QPA instead of offscreen"
    )
    args = parser.parse_args(argv)

    saved = capture_studio(
        args.output,
        width=args.width,
        height=args.height,
        theme=args.theme,
        scale=WorldScale(args.scale),
        seed=args.seed,
        landmark=args.landmark,
        zoom=args.zoom,
        offscreen=not args.live,
    )
    print(f"Captured {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
