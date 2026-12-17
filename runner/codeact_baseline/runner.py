"""Capture execution details and write task records."""
import contextlib
import json
from pathlib import Path
import sys
from types import TracebackType
from unittest.mock import patch


def snapshot(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if value not in (float("inf"), float("-inf")) and value == value else repr(value)
    if isinstance(value, (list, tuple)):
        return [snapshot(item) for item in value]
    if isinstance(value, dict):
        return {str(key): snapshot(item) for key, item in value.items()}
    return {"type": type(value).__name__, "repr": repr(value)}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(snapshot(value), ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


@contextlib.contextmanager
def record_execution_output(repl_module, captures):
    original = repl_module.io.capture_output
    original_showtraceback = repl_module.InteractiveShell.showtraceback
    traceback_count = 0

    def remove_recorder_frames(tb):
        frames = []
        while tb is not None:
            if not (tb.tb_frame.f_code.co_filename == __file__ and tb.tb_frame.f_code.co_name == "recorded"):
                frames.append(tb)
            tb = tb.tb_next
        cleaned = None
        for frame in reversed(frames):
            cleaned = TracebackType(cleaned, frame.tb_frame, frame.tb_lasti, frame.tb_lineno)
        return cleaned

    def show_original_traceback(shell, exc_tuple=None, *args, **kwargs):
        nonlocal traceback_count
        traceback_count += 1
        # Logging wrappers must not introduce extra model-visible traceback frames.
        etype, value, tb = exc_tuple if exc_tuple is not None else sys.exc_info()
        if value is not None:
            value.__traceback__ = remove_recorder_frames(value.__traceback__)
        return original_showtraceback(shell, (etype, value, remove_recorder_frames(tb)), *args, **kwargs)

    @contextlib.contextmanager
    def observed(*args, **kwargs):
        captured = None
        before = traceback_count
        try:
            with original(*args, **kwargs) as captured:
                yield captured
        finally:
            if captured is not None:
                captures.append({
                    "stdout": captured.stdout,
                    "stderr": captured.stderr,
                    "display_outputs": [snapshot(output.data) for output in captured.outputs],
                    "traceback_shown": traceback_count > before,
                })
    # The original REPL still performs execution, truncation and formatting.
    with patch.object(repl_module.io, "capture_output", observed), patch.object(
        repl_module.InteractiveShell, "showtraceback", show_original_traceback
    ):
        yield


def variable_snapshot(task):
    if task.repl is None:
        return {}
    return {
        key: snapshot(value)
        for key, value in task.repl.shell.user_ns.items()
        if not key.startswith("_") and key not in task._ns
        and key not in {"In", "Out", "get_ipython", "exit", "quit", "open"}
    }
