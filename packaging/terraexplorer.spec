# PyInstaller specification for the TerraExplorer PySide6 Windows desktop studio.
from pathlib import Path

root = Path(SPECPATH).parent
package_assets = root / "terraexplorer" / "assets"
icon = package_assets / "terraexplorer.ico"

a = Analysis(
    [str(root / "terraexplorer" / "gui.py")],
    pathex=[str(root)],
    binaries=[],
    datas=[(str(package_assets), "terraexplorer/assets")],
    hiddenimports=[
        "numpy",
        "PIL",
        "PySide6.QtCore",
        "PySide6.QtGui",
        "PySide6.QtWidgets",
        "terraexplorer.ui",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "scipy",
        "seaborn",
        "PySide6.QtNetwork",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtSql",
        "PySide6.QtTest",
        "PySide6.QtXml",
        "PySide6.QtDBus",
        "PySide6.QtPrintSupport",
        "PySide6.QtHelp",
        "PySide6.QtConcurrent",
        "PySide6.QtOpenGL",
        "PySide6.QtOpenGLWidgets",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="TerraExplorer",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=str(icon) if icon.exists() else None,
)
