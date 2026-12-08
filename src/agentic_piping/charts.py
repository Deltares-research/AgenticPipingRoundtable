"""Charts written by the director as matplotlib code.

The code is checked against an allow-list (no imports, no private attributes, no file/OS access) and
executed in a separate isolated Python process with a timeout, a scratch working directory and an
environment stripped of credentials. This is defence in depth for model-written code, not a
security boundary against a determined attacker.
"""

from __future__ import annotations

import ast
import base64
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

TIMEOUT_SECONDS = 30
MAX_CODE_CHARS = 6000
MAX_CHARTS = 6

BANNED_NAMES = {
    "open", "exec", "eval", "compile", "getattr", "setattr", "delattr", "globals", "locals",
    "vars", "input", "breakpoint", "help", "dir", "type", "memoryview", "os", "sys", "subprocess",
    "builtins", "importlib", "pathlib", "shutil", "socket", "ctypes",
}
BANNED_ATTRIBUTES = {
    "savefig", "show", "to_csv", "to_json", "to_pickle", "tofile", "save", "load", "loadtxt",
    "savetxt", "genfromtxt", "fromfile", "read", "write", "system", "popen", "eval",
}
SAFE_BUILTINS = (
    "abs all any bool dict enumerate filter float int len list map max min pow print range "
    "reversed round set slice sorted str sum tuple zip isinstance"
).split()


@dataclass(frozen=True)
class ChartImage:
    title: str
    caption: str
    png_base64: str
    code: str


class ChartError(ValueError):
    pass


def check_code(code: str) -> None:
    if len(code) > MAX_CODE_CHARS:
        raise ChartError(f"Code is longer than {MAX_CODE_CHARS} characters.")
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        raise ChartError(f"Syntax error: {error}") from error
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ChartError("Imports are not allowed; `np`, `plt` and `data` are already available.")
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom)):
            raise ChartError(f"{type(node).__name__} is not allowed.")
        if isinstance(node, ast.Name) and (node.id in BANNED_NAMES or node.id.startswith("__")):
            raise ChartError(f"Name {node.id!r} is not allowed.")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in BANNED_ATTRIBUTES):
            raise ChartError(f"Attribute {node.attr!r} is not allowed; the figure is saved for you.")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            raise ChartError("Dunder strings are not allowed.")


_RUNNER = r"""
import base64, builtins, json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

request = json.loads(sys.stdin.read())
safe = {name: getattr(builtins, name) for name in request["builtins"]}
namespace = {"__builtins__": safe, "np": np, "plt": plt, "data": request["data"]}
exec(compile(request["code"], "<chart>", "exec"), namespace)
if not plt.get_fignums():
    raise RuntimeError("The code did not create a figure; use plt.subplots().")
fig = plt.gcf()
fig.tight_layout()
fig.savefig(request["out"], format="png", dpi=110)
"""


def render_chart(code: str, data: Mapping[str, Any]) -> bytes:
    """Run the checked code and return PNG bytes; raises ChartError with a message the model can act on."""
    check_code(code)
    with tempfile.TemporaryDirectory(prefix="piping-chart-") as scratch:
        out = Path(scratch) / "chart.png"
        request = json.dumps(
            {"code": code, "data": data, "builtins": SAFE_BUILTINS, "out": str(out)}, default=str
        )
        env = {
            key: value
            for key, value in os.environ.items()
            if key.upper() in {"SYSTEMROOT", "PATH", "TEMP", "TMP", "WINDIR"}
        }
        env["MPLBACKEND"] = "Agg"
        env["MPLCONFIGDIR"] = scratch
        try:
            run = subprocess.run(
                [sys.executable, "-I", "-c", _RUNNER],
                input=request, capture_output=True, text=True, timeout=TIMEOUT_SECONDS,
                cwd=scratch, env=env,
            )
        except subprocess.TimeoutExpired as error:
            raise ChartError(f"Chart code exceeded {TIMEOUT_SECONDS}s.") from error
        if run.returncode != 0 or not out.exists():
            lines = [line for line in run.stderr.strip().splitlines() if line.strip()]
            raise ChartError(lines[-1] if lines else "Chart code failed.")
        return out.read_bytes()


def make_chart(title: str, caption: str, code: str, data: Mapping[str, Any]) -> ChartImage:
    png = render_chart(code, data)
    return ChartImage(title, caption, base64.b64encode(png).decode("ascii"), code)
