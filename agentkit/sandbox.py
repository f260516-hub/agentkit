"""Run model-written Python in a separate, restricted process.

Layers, from outside in:

1. A fresh `python -I -S` process (isolated mode: no user site-packages, no env vars
   such as PYTHONPATH, no current-directory imports) in a throwaway working directory.
2. An empty environment and POSIX resource limits: CPU seconds, address space, file
   size, number of open files and no new processes.
3. A wall-clock timeout that kills the whole process group.
4. A PEP 578 audit hook installed before the user code runs, which refuses network
   connections, subprocesses, `os.system`, ctypes, and opening files outside the
   working directory (reading the standard library stays allowed).

This is defence in depth for a single-user tool, not a security boundary against a
determined attacker: audit hooks can in principle be bypassed from Python. For
untrusted multi-tenant code, run this inside a container or VM as well.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

_PRELUDE = r'''
import sys, os
_ROOT = os.path.realpath(os.getcwd())
_STDLIB = [os.path.realpath(p) for p in sys.path if p] + [os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix)]
_BLOCKED = {"socket.connect", "socket.bind", "socket.sendto", "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn",
            "os.fork", "os.forkpty", "os.spawn", "ctypes.dlopen", "ctypes.cdata", "os.kill", "os.putenv", "os.chdir", "shutil.rmtree"}

def _hook(event, args):
    if event in _BLOCKED or event.startswith("os.exec") or event.startswith("os.spawn"):
        raise PermissionError(f"sandbox: {event} is not allowed")
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.path.realpath(os.fsdecode(args[0]))
        mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
        inside = path == _ROOT or path.startswith(_ROOT + os.sep)
        if inside:
            return
        if any(c in mode for c in "wax+"):
            raise PermissionError(f"sandbox: writing outside the working directory is not allowed ({path})")
        if not any(path.startswith(p + os.sep) or path == p for p in _STDLIB):
            raise PermissionError(f"sandbox: reading {path} is not allowed")

sys.addaudithook(_hook)
del _hook
sys.path.insert(0, _ROOT)   # let the code import modules it was given or wrote in its own folder
'''


@dataclass
class RunResult:
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool
    files: dict          # name -> size of files the code left in the working directory

    def summary(self, limit=8000) -> str:
        parts = []
        if self.timed_out:
            parts.append("[timed out]")
        if self.stdout:
            parts.append(self.stdout[:limit])
        if self.stderr:
            parts.append("[stderr]\n" + self.stderr[-limit:])
        if self.files:
            parts.append("[files] " + ", ".join(f"{k} ({v} bytes)" for k, v in sorted(self.files.items())))
        parts.append(f"[exit code {self.exit_code}]")
        return "\n".join(parts)


def _limits(cpu_seconds, memory_mb, file_mb):
    def apply():
        import resource
        os.setsid()
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        resource.setrlimit(resource.RLIMIT_AS, (memory_mb << 20, memory_mb << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (file_mb << 20, file_mb << 20))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
        try:
            resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
        except (ValueError, OSError):  # not allowed in some containers; the audit hook still blocks spawning
            pass
    return apply


def run_python(code: str, files: dict | None = None, timeout=10.0, cpu_seconds=5, memory_mb=512, file_mb=10) -> RunResult:
    """Run `code` with optional input `files` ({name: text}) copied into the working directory."""
    work = Path(tempfile.mkdtemp(prefix="agentkit-sandbox-"))
    try:
        for name, content in (files or {}).items():
            target = (work / name).resolve()
            if work.resolve() not in target.parents:
                raise ValueError(f"input file name escapes the sandbox: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        (work / "__main__.py").write_text(_PRELUDE + "\n" + "exec(compile(" + json.dumps(code) + ", '<agent code>', 'exec'), {'__name__': '__main__'})\n")
        before = {p.name for p in work.iterdir()}
        proc = subprocess.Popen([sys.executable, "-I", "-S", "__main__.py"], cwd=work, env={"PYTHONIOENCODING": "utf-8"},
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True,
                                preexec_fn=_limits(cpu_seconds, memory_mb, file_mb) if os.name == "posix" else None)
        try:
            out, err = proc.communicate(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            out, err = proc.communicate()
            timed_out = True
        made = {p.name: p.stat().st_size for p in work.iterdir() if p.name not in before and p.is_file()}
        err = err.replace(str(work), "<sandbox>")
        return RunResult(out, err, proc.returncode, timed_out, made)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def python_tool(registry, workspace=None, timeout=10.0):
    """Add a run_python tool. With a Workspace, its files are copied in (read-only copies)."""

    @registry.register(needs_approval=False)
    def run_python_code(code: str, input_files: list[str] = None) -> str:
        """Run Python 3 code in a sandbox and return its output. Use print() to show results.
        The standard library is available; there is no network access, and only files in the
        sandbox's own folder can be written. Each run starts fresh.

        Args:
            code: The full Python program to run.
            input_files: Workspace files to copy into the sandbox folder first, e.g. ["sales.csv"].
        """
        files = {}
        for name in input_files or []:
            if workspace is None:
                return "no workspace is attached, so input_files cannot be used"
            p = workspace.resolve(name)
            if not p.is_file():
                return f"no such workspace file: {name}"
            files[Path(name).name] = p.read_text(errors="replace")
        return run_python(code, files, timeout=timeout).summary()

    return registry
