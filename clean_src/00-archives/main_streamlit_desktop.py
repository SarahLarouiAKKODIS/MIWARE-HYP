"""
Desktop version of the Streamlit app (main_streamlit.py), using streamlit-desktop-app.

streamlit-desktop-app starts the Streamlit server in a background process and
shows it in a native window through pywebview. On Linux, pywebview uses the Qt
backend (PySide6 + QtWebEngine + qtpy, all in pyproject.toml).

Run in development (from the repo root):
    uv run clean_src/00-archives/main_streamlit_desktop.py

Build a standalone executable (output in ./dist/MIWARE-HYP/):
    uv run streamlit-desktop-app build clean_src/00-archives/main_streamlit.py \
        --name MIWARE-HYP \
        --pyinstaller-options --paths clean_src --collect-all rasterio \
            --collect-all PySide6 --hidden-import qtpy \
        --streamlit-options --server.maxUploadSize=4096

    Note: `build` packages main_streamlit.py with its own generated launcher
    (equivalent to this file); window size/title options here only apply to
    the development run.
"""
import os
import sys
from pathlib import Path

# pywebview: use the Qt (PySide6) backend instead of GTK, which is not installed.
os.environ.setdefault("PYWEBVIEW_GUI", "qt")
os.environ.setdefault("QT_API", "pyside6")

from streamlit_desktop_app import start_desktop_app  # noqa: E402

# When frozen by PyInstaller, bundled files live under sys._MEIPASS.
HERE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
STREAMLIT_SCRIPT = HERE / "main_streamlit.py"


def main() -> None:
    start_desktop_app(
        str(STREAMLIT_SCRIPT),
        title="MIWARE-HYP – EnMAP preprocessing",
        width=1400,
        height=900,
        options={
            # Hyperspectral cubes can be large; value in MB.
            "server.maxUploadSize": "4096",
        },
    )


if __name__ == "__main__":
    main()
