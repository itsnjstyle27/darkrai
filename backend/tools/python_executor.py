import ast
import ctypes
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set

from backend.tools.base import BaseTool, ToolResult


class SecurityViolationError(Exception):
    pass


def _worker_interpreter() -> str:
    """Return an interpreter that runs the worker as a single process.

    On Windows, ``venv\\Scripts\\python.exe`` is a launcher that starts the base
    interpreter as a child process. The Job Object below allows exactly one
    active process, so the launcher's child is refused with "Not enough quota".
    The worker imports only the standard library and runs with ``-I``, so the
    base interpreter is sufficient.
    """
    if os.name == "nt":
        base = getattr(sys, "_base_executable", None)
        if base and os.path.exists(base):
            return base
    return sys.executable


class _WindowsJobLimits:
    """Apply per-process CPU/memory caps and kill descendants on close."""

    def __init__(self, process, memory_bytes: int, cpu_seconds: int):
        # sys.platform, not os.name: mypy understands it, so it skips the Windows-only
        # ctypes calls below when it runs on Linux.
        if sys.platform != "win32":
            raise RuntimeError("Job Objects exist only on Windows.")

        from ctypes import wintypes

        class BasicLimitInformation(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IoCounters(ctypes.Structure):
            _fields_ = [
                (name, ctypes.c_ulonglong)
                for name in (
                    "ReadOperationCount",
                    "WriteOperationCount",
                    "OtherOperationCount",
                    "ReadTransferCount",
                    "WriteTransferCount",
                    "OtherTransferCount",
                )
            ]

        class ExtendedLimitInformation(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", BasicLimitInformation),
                ("IoInfo", IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        self.kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self.kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        self.kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self.kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        self.kernel32.SetInformationJobObject.restype = wintypes.BOOL
        self.kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self.kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        self.kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel32.CloseHandle.restype = wintypes.BOOL
        self.handle = self.kernel32.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())

        limit = ExtendedLimitInformation()
        # PROCESS_TIME is in 100-nanosecond units. Kill-on-close also contains
        # grandchildren created by a future worker implementation.
        limit.BasicLimitInformation.PerProcessUserTimeLimit = cpu_seconds * 10_000_000
        limit.BasicLimitInformation.ActiveProcessLimit = 1
        limit.BasicLimitInformation.LimitFlags = 0x00000002 | 0x00000008 | 0x00000100 | 0x00002000
        limit.ProcessMemoryLimit = memory_bytes
        ok = self.kernel32.SetInformationJobObject(self.handle, 9, ctypes.byref(limit), ctypes.sizeof(limit))
        if not ok:
            self.close()
            raise ctypes.WinError(ctypes.get_last_error())
        if not self.kernel32.AssignProcessToJobObject(self.handle, wintypes.HANDLE(process._handle)):
            self.close()
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if getattr(self, "handle", None):
            self.kernel32.CloseHandle(self.handle)
            self.handle = None


class SafeASTValidator(ast.NodeVisitor):
    ALLOWED_MODULES: Set[str] = {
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
    FORBIDDEN_CALLS: Set[str] = {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "input",
        "exit",
        "quit",
    }

    def visit_Import(self, node: ast.Import):
        for alias in node.names:
            base_module = alias.name.split(".")[0]
            if base_module not in self.ALLOWED_MODULES:
                raise SecurityViolationError(
                    f"Import of module '{alias.name}' is forbidden. Allowed modules: {sorted(self.ALLOWED_MODULES)}"
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.module:
            base_module = node.module.split(".")[0]
            if base_module not in self.ALLOWED_MODULES:
                raise SecurityViolationError(
                    f"Import from module '{node.module}' is forbidden. Allowed modules: {sorted(self.ALLOWED_MODULES)}"
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in self.FORBIDDEN_CALLS:
            raise SecurityViolationError(f"Call to '{node.func.id}()' is forbidden in safe sandbox.")
        if isinstance(node.func, ast.Attribute) and node.func.attr in {"format", "format_map"}:
            raise SecurityViolationError("String format field traversal is restricted in the safe sandbox.")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute):
        if node.attr.startswith("_"):
            raise SecurityViolationError(f"Access to special attribute '{node.attr}' is restricted.")
        self.generic_visit(node)


_LOAD_DATASET_CALL = re.compile(r"""load_dataset\(\s*['"]([A-Za-z0-9_\-]+)['"]\s*\)""")


class PythonExecutorTool(BaseTool):
    TIMEOUT_SECONDS: float = 5.0
    MAX_CODE_CHARS: int = 20_000
    MAX_MEMORY_BYTES: int = 512 * 1024 * 1024
    MAX_CPU_SECONDS: int = 3
    MAX_DATASET_CHARS: int = 5_000_000

    def __init__(self, dataset_loader: Optional[Callable[[str], Optional[str]]] = None):
        # Returns the CSV text of an uploaded dataset by name, or None when unknown.
        self.dataset_loader = dataset_loader

    @property
    def tool_id(self) -> str:
        return "python"

    @property
    def name(self) -> str:
        return "Python Code Executor"

    @property
    def description(self) -> str:
        return (
            "Runs short Python snippets with restricted imports, CPU/memory limits, capped output, and a hard timeout. "
            "Can read uploaded CSV datasets with load_dataset(name)."
        )

    @property
    def usage_hint(self) -> str:
        return (
            "Computation over lists, statistics, sequences, sorting/filtering, and analysis of uploaded CSV "
            "datasets. Not for web or document lookups."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": self.MAX_CODE_CHARS,
                    "description": "Python code to execute",
                },
                "datasets": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 5,
                    "description": "Uploaded dataset names the code loads (inferred from load_dataset calls if omitted)",
                },
            },
            "required": ["code"],
            "additionalProperties": False,
        }

    @property
    def output_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {"stdout": {"type": "string"}, "stderr": {"type": "string"}},
            "required": ["stdout", "stderr"],
            "additionalProperties": False,
        }

    def validate_code_safety(self, code: str):
        """Static AST analysis before execution to enforce 2.8 Runtime Safety."""
        if len(code) > self.MAX_CODE_CHARS:
            raise SecurityViolationError(f"Code exceeds the {self.MAX_CODE_CHARS}-character limit.")
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            raise SyntaxError(f"Syntax error in code: {e}") from e
        validator = SafeASTValidator()
        validator.visit(tree)

    def _collect_datasets(self, code: str, requested: Optional[List[str]]) -> Dict[str, str]:
        names = list(dict.fromkeys((requested or []) + _LOAD_DATASET_CALL.findall(code)))
        if not names:
            return {}
        if self.dataset_loader is None:
            raise ValueError("No dataset store is configured for the Python tool.")
        texts: Dict[str, str] = {}
        for name in names:
            text = self.dataset_loader(name)
            if text is None:
                raise ValueError(f"Unknown dataset {name!r}. Upload it on the Data page first.")
            texts[name] = text
        if sum(len(text) for text in texts.values()) > self.MAX_DATASET_CHARS:
            raise ValueError("Datasets exceed the 5 MB sandbox input limit.")
        return texts

    def execute(self, **kwargs) -> ToolResult:
        start_time = time.time()
        code = kwargs.get("code", "")

        if not code or not code.strip():
            return ToolResult(
                status="error",
                output=None,
                error="Empty code provided for execution.",
                execution_time=time.time() - start_time,
            )

        # 2.8 Runtime Safety: AST static analysis check
        try:
            self.validate_code_safety(code)
        except (SecurityViolationError, SyntaxError) as e:
            return ToolResult(
                status="error",
                output=None,
                error=f"Security violation / Syntax error: {e}",
                execution_time=time.time() - start_time,
            )

        try:
            datasets = self._collect_datasets(code, kwargs.get("datasets"))
        except ValueError as exc:
            return ToolResult(status="error", output=None, error=str(exc), execution_time=time.time() - start_time)
        payload = json.dumps({"code": code, "datasets": datasets}, ensure_ascii=False)

        worker_path = Path(__file__).with_name("python_worker.py")
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        process = None
        job_limits = None
        work_dir = tempfile.TemporaryDirectory(prefix="darkrai-python-")
        try:
            process = subprocess.Popen(
                [_worker_interpreter(), "-I", str(worker_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                creationflags=creation_flags,
                cwd=work_dir.name,
                close_fds=True,
                start_new_session=os.name != "nt",
            )
            if os.name == "nt":
                # Windows Job Objects provide hard process time/memory bounds.
                # Assignment follows process creation; this is a local demo
                # boundary, not a hardened hostile-code execution service.
                job_limits = _WindowsJobLimits(process, self.MAX_MEMORY_BYTES, self.MAX_CPU_SECONDS)
            try:
                stdout, stderr = process.communicate(payload, timeout=self.TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                if job_limits:
                    job_limits.close()
                    job_limits = None
                if process.poll() is None:
                    process.kill()
                process.communicate()
                return ToolResult(
                    status="error",
                    output=None,
                    error=f"Execution timed out after {self.TIMEOUT_SECONDS}s; worker process was terminated.",
                    execution_time=time.time() - start_time,
                )

            if process.returncode != 0:
                # Windows reports Job Object CPU-limit kills as STATUS_QUOTA_EXCEEDED;
                # POSIX RLIMIT_CPU delivers SIGXCPU/SIGKILL (negative return codes).
                if process.returncode in (0xC0000044, -24, -9):
                    reason = f"CPU time limit of {self.MAX_CPU_SECONDS}s exceeded; worker was terminated."
                else:
                    reason = f"Worker exited with code {process.returncode}: {stderr[-2_000:]}"
                return ToolResult(
                    status="error",
                    output=None,
                    error=reason,
                    execution_time=time.time() - start_time,
                )
            try:
                outcome = json.loads(stdout)
            except json.JSONDecodeError:
                return ToolResult(
                    status="error",
                    output=None,
                    error="Worker returned malformed output.",
                    execution_time=time.time() - start_time,
                )

            if outcome["status"] == "error":
                return ToolResult(
                    status="error",
                    output=None,
                    error=outcome["error"],
                    execution_time=time.time() - start_time,
                )
            return ToolResult(
                status="success",
                output={"stdout": outcome["stdout"], "stderr": outcome["stderr"]},
                execution_time=time.time() - start_time,
            )
        except Exception as exc:
            if job_limits:
                job_limits.close()
                job_limits = None
            if process is not None and process.poll() is None:
                process.kill()
                process.communicate()
            return ToolResult(
                status="error",
                output=None,
                error=f"Could not execute worker process: {exc}",
                execution_time=time.time() - start_time,
            )
        finally:
            if job_limits:
                job_limits.close()
            work_dir.cleanup()
