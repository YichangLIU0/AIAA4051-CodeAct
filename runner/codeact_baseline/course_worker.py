"""Isolated execution of one course task's official tools and Python state."""

import ast
import ctypes
import errno
import functools
import importlib
import json
from pathlib import Path
import signal
import sys
import time
from types import ModuleType
from unittest.mock import patch

from .runner import record_execution_output, snapshot, variable_snapshot


class ToolLimitReached(BaseException):
    pass


def load_tools(repo, category):
    """Load only the definitions above TASKS, with the official executor."""
    directory = repo / "scripts/eval/m3tooleval/tasks"
    package = ModuleType("_course_executor")
    package.__path__ = [str(directory)]
    sys.modules[package.__name__] = package
    base = importlib.import_module("_course_executor.base")
    repl = importlib.import_module("_course_executor.repl")
    filename = directory / "impl" / (category + ".py")
    package_name = "_course_executor.impl"
    if category == "web_browsing":
        filename = directory / "impl/web_browsing/__init__.py"
        package_name += ".web_browsing"
    tree = ast.parse(filename.read_text(encoding="utf-8"))
    definitions = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "TASKS" for target in node.targets):
            break
        if category == "web_browsing" and isinstance(node, ast.With) and any(
            isinstance(child, ast.Name) and child.id == "METADATA" for child in ast.walk(node)
        ):
            continue  # This file contains the answer key, not the rendered tool pages.
        definitions.append(node)
    else:
        raise RuntimeError("Expected a TASKS declaration after the official tool definitions")
    namespace = {"__name__": package_name + ".tools", "__package__": package_name, "__file__": str(filename)}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(filename), "exec"), namespace)
    tools = namespace["create_tools"]() if category == "web_browsing" else namespace["CUR_TOOLS"]
    with patch.object(base.Task, "print_task"):
        task = base.Task(category, tools, "", None)
    return task, base.ActionMode.CODE_AS_ACTION, repl


def restrict_syscalls():
    """Leave computation and existing stdio available, with no path or network I/O."""
    seccomp = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    context = seccomp.seccomp_init(0x00050000 | errno.EPERM)
    if not context:
        raise RuntimeError("Could not initialize the execution filter")
    # No open*, socket, execve, fork, ptrace, filesystem mutations, or descriptor passing.
    available = """read write readv writev close lseek fstat newfstatat ioctl
        mmap mprotect munmap mremap brk madvise futex getrandom getpid gettid
        getuid geteuid getgid getegid clock_gettime clock_getres clock_nanosleep
        nanosleep gettimeofday time getrusage times sched_yield uname
        rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack setitimer getitimer
        getcwd exit exit_group"""
    try:
        for name in available.split():
            number = seccomp.seccomp_syscall_resolve_name(name.encode("ascii"))
            if number >= 0 and seccomp.seccomp_rule_add(context, 0x7FFF0000, number, 0) != 0:
                raise RuntimeError("Could not permit " + name)
        if seccomp.seccomp_load(context) != 0:
            raise RuntimeError("Could not enable the execution filter")
    finally:
        seccomp.seccomp_release(context)


BLOCKED_NAMES = {
    "open", "eval", "exec", "compile", "globals", "locals", "vars", "dir", "getattr", "setattr",
    "delattr", "breakpoint", "help", "input", "get_ipython", "display", "exit", "quit", "In", "Out",
}
COMPUTATION_MODULES = {"collections", "decimal", "functools", "itertools", "math", "operator", "re", "statistics", "string"}


def check_code(source, mode="exec"):
    for node in ast.walk(ast.parse(source, mode=mode)):
        if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in BLOCKED_NAMES):
            raise ValueError("Use only documented tools and ordinary Python computation.")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("Private attributes are outside the course execution contract.")
        if isinstance(node, ast.Import) and any(alias.name not in COMPUTATION_MODULES for alias in node.names):
            raise ValueError("Only computation modules may be imported in Action blocks.")
        if isinstance(node, ast.ImportFrom) and (node.level or node.module not in COMPUTATION_MODULES
                                                or any(alias.name.startswith("_") or alias.name == "*" for alias in node.names)):
            raise ValueError("Only public names of computation modules may be imported in Action blocks.")


class Executor:
    def __init__(self, task, mode, repl, limits):
        self.task, self.mode, self.repl = task, mode, repl
        self.limits = limits
        self.attempts = 0
        self.events = []
        for name, function in task._ns.items():
            task._ns[name] = self.record(name, function)
        task.repl = repl.PythonREPL(task._ns, timeout=limits["action_seconds"])
        # An in-memory history preserves the official display without writing host files.
        task.repl.shell.history_manager.enabled = False

    def record(self, name, function):
        @functools.wraps(function)
        def call(*args, **kwargs):
            event = {"tool": name, "args": snapshot(args), "kwargs": snapshot(kwargs)}
            self.events.append(event)
            if self.attempts >= self.limits["tool_attempts_per_task"] or self.action_attempts >= self.limits["tool_attempts_per_action"]:
                event.update(status="blocked", exception={"type": "ToolLimitReached", "message": "Tool call limit reached. Call was not executed."})
                raise ToolLimitReached(event["exception"]["message"])
            self.attempts += 1
            self.action_attempts += 1
            start = time.monotonic()
            try:
                if name == "calculator":
                    expression = args[0] if args else kwargs.get("expression")
                    if isinstance(expression, str):
                        try:
                            check_code(expression, "eval")
                        except SyntaxError:
                            pass  # The official calculator handles malformed expressions.
                result = function(*args, **kwargs)
                event.update(status="returned", return_value=snapshot(result))
                return result
            except BaseException as exc:
                event.update(status="exception", exception={"type": type(exc).__name__, "message": str(exc)})
                raise
            finally:
                event["seconds"] = time.monotonic() - start
        return call

    def execute(self, code, seconds):
        self.events = []
        self.action_attempts = 0
        captures = []
        try:
            check_code(code)
        except (SyntaxError, ValueError) as exc:
            result = f"{type(exc).__name__}: {exc}"
        else:
            # The official REPL uses integer alarms. Use the remaining task time if shorter.
            @self.repl.contextmanager
            def time_limit(_seconds):
                def timeout(_signum, _frame):
                    raise TimeoutError("Code block time limit reached.")
                previous = signal.signal(signal.SIGALRM, timeout)
                signal.setitimer(signal.ITIMER_REAL, seconds)
                try:
                    yield
                finally:
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    signal.signal(signal.SIGALRM, previous)
            with patch.object(self.task.repl, "time_limit", time_limit), record_execution_output(self.repl, captures):
                result = self.task.execute_action(code, self.mode)
        return {"execution_result": snapshot(result), "original_feedback": str(result), "raw_execution": captures, "tool_calls": self.events,
                "python_variables": variable_snapshot(self.task), "tool_attempts_task": self.attempts,
                "tool_attempts_action": self.action_attempts}


def main():
    repo, category, config = sys.argv[1:]
    limits = json.loads(config)
    task, mode, repl = load_tools(Path(repo), category)
    # Warm the display and computation imports before closing filesystem access.
    for name in sorted(COMPUTATION_MODULES):
        importlib.import_module(name)
    import IPython.core.ultratb  # noqa: F401
    executor = Executor(task, mode, repl, limits)
    restrict_syscalls()
    print(json.dumps({"ready": True, "tools": list(task._ns)}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        result = executor.execute(request["code"], request["seconds"])
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
