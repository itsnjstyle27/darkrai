"""Minimal subprocess entry point for restricted Python snippets.

This file intentionally imports only the standard library so worker startup does
not re-import the API server, PyTorch, or the sentence-transformer models.
"""

import contextlib
import io
import json
import sys


def _apply_posix_limits() -> None:
    """Set hard CPU/address-space/file/process limits before running user code."""
    if sys.platform == "win32":
        return  # Windows limits are assigned by the parent through a Job Object.
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (2, 3))
        memory = 512 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))
        if hasattr(resource, "RLIMIT_NPROC"):
            resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
    except (ImportError, OSError, ValueError, AttributeError):
        # The parent still enforces the wall-clock timeout and output cap.
        pass


MAX_CODE_CHARS = 20_000
MAX_OUTPUT_CHARS = 32_768
ALLOWED_MODULES = {
    "math",
    "json",
    "random",
    "re",
    "datetime",
    "collections",
    "itertools",
    "functools",
    "statistics",
    "string",
    "decimal",
}


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level != 0 or name.split(".")[0] not in ALLOWED_MODULES:
        raise ImportError(f"Import of module {name!r} is not allowed")
    return __import__(name, globals, locals, fromlist, level)


class CappedTextBuffer(io.StringIO):
    def __init__(self):
        super().__init__()
        self.truncated = False

    def write(self, value: str) -> int:
        remaining = MAX_OUTPUT_CHARS - self.tell()
        if remaining > 0:
            super().write(value[:remaining])
        if len(value) > remaining:
            self.truncated = True
        return len(value)


def main() -> None:
    _apply_posix_limits()
    code = sys.stdin.read(MAX_CODE_CHARS + 1)
    if len(code) > MAX_CODE_CHARS:
        sys.stdout.write(json.dumps({"status": "error", "error": "Code exceeds the input limit."}))
        return

    stdout = CappedTextBuffer()
    stderr = CappedTextBuffer()
    builtins = {
        "print": print,
        "range": range,
        "len": len,
        "int": int,
        "float": float,
        "str": str,
        "bool": bool,
        "list": list,
        "dict": dict,
        "set": set,
        "tuple": tuple,
        "sum": sum,
        "min": min,
        "max": max,
        "abs": abs,
        "round": round,
        "sorted": sorted,
        "enumerate": enumerate,
        "zip": zip,
        "filter": filter,
        "map": map,
        "all": all,
        "any": any,
        "isinstance": isinstance,
        "type": type,
        "Exception": Exception,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "IndexError": IndexError,
        "__import__": _safe_import,
    }
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            # One namespace, as in a normal module: separate globals/locals would hide
            # top-level functions from comprehensions and other functions.
            exec(code, {"__builtins__": builtins, "__name__": "__darkrai_snippet__"})
        result = {
            "status": "success",
            "stdout": stdout.getvalue() + ("\n[output truncated]" if stdout.truncated else ""),
            "stderr": stderr.getvalue() + ("\n[output truncated]" if stderr.truncated else ""),
        }
    except MemoryError:
        result = {"status": "error", "error": "MemoryError: the snippet exceeded the worker memory limit"}
    except BaseException as exc:
        result = {"status": "error", "error": f"{type(exc).__name__}: {exc}"[:2_000]}
    sys.stdout.write(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
