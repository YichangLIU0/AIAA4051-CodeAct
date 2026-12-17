# 从指定版本的 CodeAct 加载官方任务、执行器和输出解析逻辑，供实验主程序调用。
"""加载官方任务代码和原始后处理函数，跳过 main.py 的主程序。"""

import ast
import contextlib
import hashlib
import importlib.util
import io
from pathlib import Path
import re
import subprocess
import sys
import uuid


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_COMMIT = "d607f56c9cfe9e8632ebaf65dcaf2b4b7fe1c6f8"
DEFAULT_REPO = PROJECT_ROOT / "references" / "code-act"


def load_official(repo=DEFAULT_REPO):
    repo = Path(repo).resolve()
    directory = repo / "scripts" / "eval" / "m3tooleval"
    if not (directory / "tasks" / "__init__.py").is_file():
        raise RuntimeError("Official repository missing; see scripts/setup_eval.sh")
    head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != OFFICIAL_COMMIT:
        raise RuntimeError(f"Expected official commit {OFFICIAL_COMMIT}, got {head}")
    changed = subprocess.check_output(
        ["git", "-c", "core.autocrlf=true", "-C", str(repo), "diff", "HEAD", "--", "scripts/eval/m3tooleval"],
        text=True,
    )
    if changed:
        raise RuntimeError("Official M3ToolEval files have local modifications")
    # 每次使用独立包名，确保任务对象和有状态工具的工厂函数都重新创建。
    name = "_codeact_official_" + uuid.uuid4().hex
    spec = importlib.util.spec_from_file_location(
        name, directory / "tasks" / "__init__.py",
        submodule_search_locations=[str(directory / "tasks")],
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules[name] = package
    # 构建任务时会打印参考答案，必须截留这些输出，避免泄露给智能体。
    construction_output = io.StringIO()
    with contextlib.redirect_stdout(construction_output), contextlib.redirect_stderr(construction_output):
        spec.loader.exec_module(package)
        tasks = list(package.get_task_iterator())
    source = (directory / "main.py").read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "postprocess_fn")
    namespace = {"re": re}
    # 只执行原始后处理函数，跳过命令行入口、API 客户端和无关依赖。
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(directory / "main.py"), "exec"), namespace)
    fingerprints = {}
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".json", ".jsonl"}:
            fingerprints[str(path.relative_to(repo))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "tasks": {task.name: task for task in tasks},
        "ActionMode": package.ActionMode,
        "Task": package.Task,
        "postprocess": namespace["postprocess_fn"],
        "repl_module": sys.modules[name + ".repl"],
        "provenance": {"commit": head, "files_sha256": fingerprints},
    }
