"""Native file and folder pickers. They open on the PC running the app, which is
where the browser is too, because the web page only listens on localhost."""

import subprocess
import sys

from .ingest import SUFFIXES

# Tk must run on a main thread, which Streamlit scripts don't, so use a process.
_DIALOG = """
import ctypes, sys, tkinter
from tkinter import filedialog
if sys.platform == "win32":
    ctypes.windll.shcore.SetProcessDpiAwareness(1)  # avoid a blurry window
root = tkinter.Tk()
root.withdraw()
root.attributes("-topmost", True)  # otherwise it opens behind the browser
if sys.argv[1] == "folder":
    path = filedialog.askdirectory(
        parent=root, title="Choose a folder to import", mustexist=True
    )
    paths = [path] if path else []
else:
    paths = filedialog.askopenfilenames(
        parent=root, title="Choose files to import", filetypes=[("Documents", sys.argv[2])]
    )
sys.stdout.buffer.write("\\n".join(paths).encode("utf-8"))
"""


def _choose(kind):
    patterns = " ".join(f"*{suffix}" for suffix in sorted(SUFFIXES))
    result = subprocess.run([sys.executable, "-c", _DIALOG, kind, patterns], capture_output=True)
    if result.returncode:
        reason = result.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(reason[-1] if reason else "the window closed unexpectedly")
    return result.stdout.decode("utf-8").splitlines()


def choose_folder():
    """Return a list with the chosen folder, or an empty list if cancelled."""
    return _choose("folder")


def choose_files():
    """Return the chosen files, or an empty list if cancelled."""
    return _choose("files")
