"""Run DEV or EVAL with the course supplement's unmodified JSON files."""

import argparse
from collections import Counter
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation, localcontext
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .batch import validate_manifest
from .runner import write_json
from .upstream import DEFAULT_REPO, OFFICIAL_COMMIT, PROJECT_ROOT, load_official


SETTINGS = PROJECT_ROOT / "configs/course-runtime_settings.json"
MANIFEST = PROJECT_ROOT / "configs/course-split_manifest.json"
SMOKE_TASK = "web_browsing/price_of_legendary_wand"
SAMPLING_PARAMS = {"temperature": 0.7, "top_p": 1.0, "top_k": -1}
SIGNATURE_CHANGES = {
    "Signature: find_flights(destination: str, date: str)": "Signature: find_flights(from_location: str, to_location: str, date: str)",
    "Signature: reverse_string(string: str)": "Signature: reverse_string(s: str)",
    "Signature: string_length(string: str)": "Signature: string_length(s: str)",
}


def load_course(split="DEV"):
    settings = json.loads(SETTINGS.read_text(encoding="utf-8-sig"))
    splits = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    if set(splits) != {"DEV", "EVAL"}:
        raise ValueError("Expected DEV and EVAL in the course manifest")
    official_ids = json.loads((PROJECT_ROOT / "records/official-task-ids.json").read_text(encoding="utf-8"))
    manifest = {"official_commit": settings["code_commit"], "manifest_type": "course_subset",
                "course_task_ids_confirmed": True,
                "splits": {"development": splits["DEV"], "evaluation": splits["EVAL"]}}
    task_ids = validate_manifest(manifest, {"DEV": "development", "EVAL": "evaluation"}[split],
                                 official_ids, allow_evaluation=True)
    return settings, task_ids


def course_prompt(task, mode, settings):
    prompt = task.get_prompt(mode)
    for before, after in SIGNATURE_CHANGES.items():
        prompt = prompt.replace(before, after)
    return prompt + settings["initial_contract"]


def score_answer(answer, reference):
    if answer is None:
        return False
    if isinstance(reference, str):
        return answer.strip() == reference.strip()
    if type(reference) not in (int, float, Decimal):
        raise TypeError(f"Unsupported course reference type: {type(reference).__name__}")
    try:
        actual, expected = Decimal(answer.strip()), Decimal(str(reference))
        if not actual.is_finite() or not expected.is_finite():
            return False
        with localcontext() as ctx:
            ctx.prec = max(28, len(actual.as_tuple().digits) + len(expected.as_tuple().digits) + 8)
            return abs(actual - expected) <= Decimal("1e-6")
    except (InvalidOperation, ArithmeticError):
        return False


REFERENCE_CONDITIONS = ("C_REF", "C_REF_SINGLE_LINE", "C_REF_UNNUMBERED", "C_REF_NO_SHORTER_RULE")
SUPPORTED_CONDITIONS = ("A", "B", *REFERENCE_CONDITIONS)


def visible_feedback(original, events, condition, settings):
    """A keeps Python output. B adds a full trace. C_REF replaces duplicate returns."""
    if condition not in SUPPORTED_CONDITIONS:
        raise ValueError(f"Unknown feedback condition: {condition}")
    limit, marker = settings["limits"]["feedback_characters"], settings["truncation_marker"]
    text = original
    if condition != "A" and events:
        fmt = settings["full_trace_format"]
        text = full_trace_feedback(original, events, fmt)
        if condition in REFERENCE_CONDITIONS:
            # A truncated final line cannot establish an exact match.
            output = original.split("\n")
            if original.endswith(marker):
                output = original[:-len(marker)].split("\n")[:-1]
            compact = full_trace_feedback(original, events, fmt, output,
                                          single_line=condition == "C_REF_SINGLE_LINE",
                                          allow_longer_reference=condition == "C_REF_NO_SHORTER_RULE")
            if len(compact) <= limit:
                if condition == "C_REF_UNNUMBERED":
                    return full_trace_feedback(original, events, fmt, output, unnumbered=True)
                return compact
    if len(text) > limit:
        text = text[:limit - len(marker)] + marker
    return text


def full_trace_feedback(original, events, fmt, output_lines=None, *,
                        single_line=False, unnumbered=False, allow_longer_reference=False):
    trace = []
    for index, event in enumerate(events, 1):
        if event["status"] == "returned":
            result = event["return_value"]
            outcome = repr(result)
            if output_lines is not None:
                candidates = (outcome, result) if isinstance(result, str) else (outcome,)
                reference = None
                for candidate in candidates:
                    lines = candidate.split("\n")
                    if single_line and len(lines) != 1:
                        continue
                    for start in range(len(output_lines) - len(lines) + 1):
                        end = start + len(lines)
                        if output_lines[start:end] == lines:
                            span = f"line {end}" if len(lines) == 1 else f"lines {start + 1}-{end}"
                            marker = f"[Python output {span}]"
                            if (len(marker) < len(reference or outcome)
                                    or (reference is None and allow_longer_reference)):
                                reference = marker
                            break
                if reference is not None:
                    outcome = "[see Python output]" if unnumbered else reference
        else:
            error = event["exception"]
            outcome = error["type"] + ": " + error["message"]
        trace.append(fmt["event"].format(index=index, tool=event["tool"], args_repr=repr(event["args"]),
                     kwargs_repr=repr(event["kwargs"]), execution_status=event["status"], result_or_error=outcome))
    return fmt["prefix"] + "\n".join(trace) + fmt["python_separator"] + original


class TaskDeadline(BaseException):
    pass


@contextmanager
def deadline(seconds):
    def expire(_signum, _frame):
        raise TaskDeadline
    previous = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class Worker:
    def __init__(self, repo, category, limits, stderr):
        self.scratch = tempfile.TemporaryDirectory(prefix="codeact-course-")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "codeact_baseline.course_worker", str(repo), category, json.dumps(limits)],
            cwd=PROJECT_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
            encoding="utf-8", close_fds=True, env={"PATH": os.defpath, "LANG": "C.UTF-8",
                "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "IPYTHONDIR": self.scratch.name,
                **({"LD_LIBRARY_PATH": os.environ["LD_LIBRARY_PATH"]} if "LD_LIBRARY_PATH" in os.environ else {})},
        )

    def receive(self):
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Isolated interpreter exited. See worker.stderr.log.")
        return json.loads(line)

    def execute(self, code, seconds):
        self.proc.stdin.write(json.dumps({"code": code, "seconds": seconds}, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        return self.receive()

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        self.proc.stdout.close()
        self.proc.stdin.close()
        self.scratch.cleanup()


class ContextLimit(Exception):
    pass


class CourseAPI:
    def __init__(self, base, api_key, settings):
        url = urlsplit(base)
        if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "localhost", "::1"}
                or url.path.rstrip("/") != "/v1" or url.username or url.query or url.fragment):
            raise ValueError("Use the job-local vLLM HTTP endpoint")
        self.base = base.rstrip("/")
        self.model = settings["model"]["repository"].split("/")[-1]
        self.settings = settings
        self.headers = {"Content-Type": "application/json", "Authorization": "Bearer " + api_key}

    def post(self, path, payload, remaining):
        request = Request(path, json.dumps(payload).encode("utf-8"), headers=self.headers)
        try:
            with urlopen(request, timeout=max(0.001, remaining)) as stream:
                return json.load(stream)
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1000]
            if exc.code == 400 and "context length" in detail.lower():
                raise ContextLimit from None
            raise RuntimeError(f"Local vLLM HTTP {exc.code}: {detail}") from None

    def request_for(self, messages, cap, remaining):
        settings = self.settings
        backend = settings["backend_options"]["vllm"]
        body = {"model": self.model, "messages": messages}
        tokenization = self.post(self.base[:-3] + "/tokenize", {
            **body, "chat_template_kwargs": backend["extra_body"]["chat_template_kwargs"]}, remaining)
        count = tokenization["count"]
        context = settings["limits"]["context_tokens"]
        if tokenization["max_model_len"] != context:
            raise RuntimeError("vLLM context limit differs from the course runtime settings")
        cap = min(cap, context - count)
        if cap < 1:
            raise ContextLimit
        sampling = {name: backend[name] for name in SAMPLING_PARAMS if name in backend}
        return {**body, **sampling, "max_tokens": cap, "stream": False,
                "stop": settings["stop_text"], "seed": settings["model"]["seed"], **backend["extra_body"]}, count

    def complete(self, payload, remaining):
        return self.post(self.base + "/chat/completions", payload, remaining)


def interaction_budget_exhausted(limits, interaction_turns, generated_tokens, tool_attempts):
    return (interaction_turns >= limits["interaction_turns"]
            or limits["total_generated_tokens"] - generated_tokens <= limits["final_answer_tokens"]
            or tool_attempts >= limits["tool_attempts_per_task"])


def run_episode(upstream, task, condition, settings, client, folder, repo):
    folder.mkdir(parents=True, exist_ok=False)
    limits = settings["limits"]
    prompt = course_prompt(task, upstream["ActionMode"].CODE_AS_ACTION, settings)
    messages = [{"role": "user", "content": prompt}]
    start = time.monotonic()
    remaining = lambda: limits["task_seconds"] - (time.monotonic() - start)
    total_input = total_output = model_calls = tool_calls = blocked_calls = 0
    end_reason, answer, error, record = "budget_exhausted", None, None, None
    worker = None
    with (folder / "trajectory.jsonl").open("x", encoding="utf-8") as log, (folder / "worker.stderr.log").open("x", encoding="utf-8") as stderr:
        try:
            with deadline(max(0.001, remaining())):
                worker = Worker(repo, task.name.split("/")[0], limits, stderr)
                identity = worker.receive()
                if identity != {"ready": True, "tools": list(task._ns)}:
                    raise RuntimeError("Official task and isolated worker tool sets differ")
                interaction_turns = 0
                while True:
                    available = limits["total_generated_tokens"] - total_output
                    final = interaction_budget_exhausted(limits, interaction_turns, total_output, tool_calls)
                    if final:
                        messages.append({"role": "user", "content": settings["final_answer_request"]})
                        cap = min(available, limits["final_answer_tokens"])
                    else:
                        interaction_turns += 1
                        cap = min(available - limits["final_answer_tokens"], limits["tokens_per_interaction"])
                    payload, prompt_tokens = client.request_for(list(messages), cap, remaining())
                    model_calls += 1
                    record = {"turn_id": model_calls, "phase": "final" if final else "interaction",
                              "model_input": list(messages), "api": {"request": payload}, "prompt_tokens_preflight": prompt_tokens}
                    call_started = time.monotonic()
                    response = client.complete(payload, remaining())
                    usage = response["usage"]
                    record["api"].update(response=response, usage=usage, seconds=time.monotonic() - call_started)
                    n_input, n_output = usage["prompt_tokens"], usage["completion_tokens"]
                    if n_input != prompt_tokens or not 0 <= n_output <= payload["max_tokens"]:
                        raise RuntimeError("vLLM token accounting differs from the request budget")
                    total_input += n_input
                    total_output += n_output
                    message = response["choices"][0]["message"]
                    if message.get("reasoning") or message.get("reasoning_content") or not isinstance(message.get("content"), str):
                        raise RuntimeError("Unexpected local vLLM non-thinking response")
                    generation = message["content"]
                    processed = upstream["postprocess"](generation)
                    parsed = task.parse_generation(processed)
                    record.update(raw_generation=generation, postprocessed_generation=processed, parsed=parsed)
                    messages.append({"role": "assistant", "content": processed})
                    if parsed["type"] == "answer":
                        answer, end_reason = parsed["content"], "final_answer"
                    elif final:
                        end_reason = "final_turn_without_answer"
                    elif n_input + n_output >= limits["context_tokens"]:
                        end_reason = "context_limit"
                    elif parsed["type"] == "action":
                        outcome = worker.execute(parsed["content"], max(0.001, min(remaining(), limits["action_seconds"])))
                        record.update(outcome)
                        tool_calls = outcome["tool_attempts_task"]
                        blocked_calls += sum(event["status"] == "blocked" for event in outcome["tool_calls"])
                        original = outcome["original_feedback"]
                        if parsed.get("extra_info"):
                            original += "\n*Extra reminder: " + parsed["extra_info"]
                        record["original_feedback"] = original
                        record["model_visible_feedback"] = visible_feedback(
                            original, outcome["tool_calls"], condition, settings,
                        )
                    else:
                        record["model_visible_feedback"] = visible_feedback(parsed["content"], [], condition, settings)
                    if "model_visible_feedback" in record:
                        messages.append({"role": "user", "content": record["model_visible_feedback"]})
                    log.write(json.dumps(record, ensure_ascii=False) + "\n")
                    log.flush()
                    record = None
                    if end_reason != "budget_exhausted":
                        break
        except ContextLimit:
            end_reason = "context_limit"
        except (TaskDeadline, TimeoutError):
            end_reason = "task_time_limit"
        except (RuntimeError, ValueError, KeyError, OSError, URLError) as exc:
            end_reason = "runtime_error"
            error = {"type": type(exc).__name__, "message": str(exc)}
        finally:
            if record is not None:
                record["interrupted"] = end_reason
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
            if worker is not None:
                worker.close()
    success = score_answer(answer, task.expected_output)
    result = {"task_id": task.name, "condition": condition, "success": success, "final_answer": answer,
              "end_reason": end_reason, "error": error, "model_calls": model_calls, "tool_calls": tool_calls,
              "blocked_tool_attempts": blocked_calls, "input_tokens": total_input, "output_tokens": total_output,
              "token_usage_complete": record is None or "usage" in record["api"], "wall_seconds": time.monotonic() - start,
              "state_isolation": "fresh subprocess with only the task's tools and an in-memory interpreter"}
    write_json(folder / "prediction.json", result)
    write_json(folder / "offline_score.json", {"task_id": task.name, "prediction": answer,
               "reference_answer": task.expected_output, "success": success, "scorer": "course Decimal/exact string"})
    return result


def summarize(rows):
    report = {}
    for condition in SUPPORTED_CONDITIONS:
        group = [r for r in rows if r["condition"] == condition]
        count = len(group)
        if not count:
            continue
        success = sum(r["success"] for r in group)
        stats = {"tasks": count, "successful_tasks": success, "success_rate": success / count,
                 "end_reasons": dict(Counter(r["end_reason"] for r in group))}
        for field in ("model_calls", "tool_calls", "input_tokens", "output_tokens", "wall_seconds"):
            total = sum(r[field] for r in group)
            complete = field not in {"input_tokens", "output_tokens"} or all(r["token_usage_complete"] for r in group)
            stats[f"mean_{field}"] = total / count if complete else None
            stats[f"known_{field}_total"] = total
        report[condition] = stats
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("DEV", "EVAL"), default="DEV")
    parser.add_argument("--conditions", nargs="+", choices=SUPPORTED_CONDITIONS, default=["A", "B"])
    parser.add_argument("--seed", type=int, help="Override the model request seed in the course settings")
    parser.add_argument("--sampling", action="store_true", help="Use the paired sampling protocol")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if len(args.conditions) != len(set(args.conditions)):
        parser.error("--conditions cannot contain duplicates")
    settings, task_ids = load_course(args.split)
    if args.seed is not None:
        if not 0 <= args.seed < 2**31:
            parser.error("--seed must be a non-negative 32-bit signed integer")
        settings["model"]["seed"] = args.seed
    if args.sampling:
        settings["backend_options"]["vllm"].update(SAMPLING_PARAMS)
    plan = {"official_commit": OFFICIAL_COMMIT, "split": args.split, "tasks": task_ids, "conditions": args.conditions,
            "planned_runs": len(args.conditions) * len(task_ids), "verification_task": SMOKE_TASK, "model": settings["model"],
            "temperature": settings["backend_options"]["vllm"]["temperature"],
            "limits": settings["limits"], "settings_sha256": hashlib.sha256(SETTINGS.read_bytes()).hexdigest(),
            "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest()}
    if args.sampling:
        plan["sampling"] = SAMPLING_PARAMS
    print(json.dumps(plan, ensure_ascii=False), flush=True)
    if args.dry_run:
        return
    repo = args.repo.resolve()
    upstream = load_official(repo)
    client = CourseAPI(os.environ["CODEACT_API_BASE"], os.environ.get("CODEACT_API_KEY", ""), settings)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "plan.json", plan)
    write_json(args.output / "runtime_settings.json", settings)
    (args.output / "split_manifest.json").write_bytes(MANIFEST.read_bytes())
    write_json(args.output / "upstream.json", upstream["provenance"])
    smoke = run_episode(upstream, upstream["tasks"][SMOKE_TASK], "A", settings, client, args.output / "verification", repo)
    smoke["environment_reverified"] = smoke["model_calls"] > 0 and smoke["tool_calls"] > 0 and smoke["final_answer"] is not None
    write_json(args.output / "verification.json", smoke)
    print(json.dumps({"verification": smoke}, ensure_ascii=False), flush=True)
    if not smoke["environment_reverified"]:
        raise SystemExit("Course environment interaction did not reach a final answer after tool use.")
    rows = []
    for index, task_id in enumerate(task_ids, 1):
        for condition in args.conditions:
            folder = args.output / f"task_{index:02d}" / condition
            result = run_episode(upstream, upstream["tasks"][task_id], condition, settings, client, folder, repo)
            result["output_directory"] = folder.relative_to(args.output).as_posix()
            rows.append(result)
            write_json(args.output / "summary.json", {"split": args.split, "planned_runs": plan["planned_runs"],
                       "rows": rows, "complete": len(rows) == plan["planned_runs"], "by_condition": summarize(rows)})
            print(json.dumps({"finished_runs": len(rows), "planned_runs": plan["planned_runs"], **result}, ensure_ascii=False), flush=True)
    if any(r["end_reason"] == "runtime_error" for r in rows):
        raise SystemExit("Batch retained one or more infrastructure/runtime failures. Inspect the logs.")


if __name__ == "__main__":
    main()
