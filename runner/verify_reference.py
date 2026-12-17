# 根据逐轮记录重建反馈，核对下一轮请求、最终评分和模型报告的 token 用量。
"""根据运行日志重建 C_REF 反馈，核对评分和 API 用量。"""

import argparse
import json
from collections import Counter
from pathlib import Path

from codeact_baseline.course import (
    MANIFEST, SAMPLING_PARAMS, SUPPORTED_CONDITIONS,
    load_course, score_answer, summarize, visible_feedback,
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(ok, location, message):
    if not ok:
        raise ValueError(f"{location}: {message}")


def verify_episode(folder, row, settings):
    prediction = read(folder / "prediction.json")
    score = read(folder / "offline_score.json")
    check(all(row[k] == v for k, v in prediction.items()), folder, "prediction differs from summary")
    check(row["token_usage_complete"] and row["end_reason"] != "runtime_error", folder, "incomplete run")
    check(score["task_id"] == row["task_id"] and score["prediction"] == row["final_answer"], folder,
          "score belongs to another task or prediction")
    correct = score_answer(row["final_answer"], score["reference_answer"])
    check(correct == row["success"] == score["success"], folder, "recomputed score differs")
    turns = [json.loads(line) for line in (folder / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]
    check(turns and len(turns) == row["model_calls"], folder, "model-call count differs")

    counts = Counter(tasks=1, correct=int(correct), model_calls=len(turns), reference_rounds=0,
                     delivered_reference_rounds=0, tool_calls=0, blocked_tool_attempts=0)
    answer = None
    for index, turn in enumerate(turns):
        location = f"{folder} turn {index + 1}"
        api = turn["api"]
        messages = api["request"]["messages"]
        check(turn["turn_id"] == index + 1 and turn["model_input"] == messages, location, "request differs")
        check(api["request"]["seed"] == settings["model"]["seed"], location, "request seed differs")
        backend = settings["backend_options"]["vllm"]
        for name in SAMPLING_PARAMS:
            if name in backend:
                check(api["request"][name] == backend[name], location, f"request {name} differs")
        usage = api["response"]["usage"]
        check(usage == api["usage"] and usage["prompt_tokens"] == turn["prompt_tokens_preflight"],
              location, "API and preflight usage differ")
        check(usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"],
              location, "response total_tokens differs")
        counts["input_tokens"] += usage["prompt_tokens"]
        counts["output_tokens"] += usage["completion_tokens"]
        check(turn["raw_generation"] == api["response"]["choices"][0]["message"]["content"],
              location, "generated text differs from the API response")
        events = turn.get("tool_calls", [])
        blocked = sum(e["status"] == "blocked" for e in events)
        counts["tool_calls"] += len(events) - blocked
        counts["blocked_tool_attempts"] += blocked

        parsed = turn["parsed"]
        if parsed["type"] == "answer":
            check(index == len(turns) - 1, location, "additional turn after answer")
            answer = parsed["content"]
        if "model_visible_feedback" not in turn:
            check(index == len(turns) - 1, location, "intermediate turn missing feedback")
            continue
        original = turn.get("original_feedback", parsed["content"])
        feedback = visible_feedback(original, events, row["condition"], settings)
        changed = feedback != visible_feedback(original, events, "B", settings)
        check(feedback == turn["model_visible_feedback"], location, "feedback differs")
        counts["reference_rounds"] += changed
        if index + 1 < len(turns):
            next_turn = turns[index + 1]
            # 重新拼接下一轮的完整输入，确认生成的反馈确实传给了模型。
            history = messages + [{"role": "assistant", "content": turn["postprocessed_generation"]},
                                  {"role": "user", "content": feedback}]
            if next_turn["phase"] == "final":
                history.append({"role": "user", "content": settings["final_answer_request"]})
            check(history == next_turn["api"]["request"]["messages"], location, "next request history differs")
            counts["delivered_reference_rounds"] += changed

    check(answer == row["final_answer"], folder, "final answer differs from the trajectory")
    for field in ("input_tokens", "output_tokens", "tool_calls", "blocked_tool_attempts"):
        check(counts[field] == row[field], folder, f"{field} total differs")
    return counts


def verify(root, condition="C_REF"):
    summary = read(root / "summary.json")
    split = summary["split"]
    check(split in ("DEV", "EVAL") and summary["complete"], root, "expected a complete DEV or EVAL run")
    settings, tasks = load_course(split)
    check(read(root / "split_manifest.json") == read(MANIFEST), root, "course split differs")
    plan_path = root / "plan.json"
    if plan_path.is_file():
        plan = read(plan_path)
        check(plan["split"] == split and plan["tasks"] == tasks and condition in plan["conditions"],
              root, "run plan differs")
        settings["model"]["seed"] = plan["model"]["seed"]
        if "sampling" in plan:
            check(plan["sampling"] == SAMPLING_PARAMS, root, "unexpected sampling parameters")
            settings["backend_options"]["vllm"].update(SAMPLING_PARAMS)
    check(read(root / "runtime_settings.json") == settings, root, "runtime settings differ")
    rows = [row for row in summary["rows"] if row["condition"] == condition]
    check([r["task_id"] for r in rows] == tasks, root, "task IDs or order differ")
    check(summary["by_condition"][condition] == summarize(rows)[condition], root, "aggregate differs")
    counts = Counter()
    for index, row in enumerate(rows, 1):
        counts.update(verify_episode(root / f"task_{index:02d}" / condition, row, settings))
    counts["total_tokens"] = counts["input_tokens"] + counts["output_tokens"]
    return {"split": split, **counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path, nargs="*",
                        help="One or more course run directories containing summary.json; defaults to the three reported full C ablation repeats")
    parser.add_argument("--json", action="store_true", help="Print machine-readable totals")
    parser.add_argument("--condition", choices=SUPPORTED_CONDITIONS, default="C_REF")
    args = parser.parse_args()
    reference = Path(__file__).resolve().parents[1] / "Section5_Reproduction/raw/ablation_DEV/982829"
    roots = args.run_directory or [reference / str(i) for i in range(1, 4)]
    reports = [verify(root, args.condition) for root in roots]
    if args.json:
        print(json.dumps(reports, indent=2))
    else:
        for r in reports:
            print(f"{r['split']} {args.condition}: {r['correct']}/{r['tasks']} correct, "
                  f"{r['input_tokens']:,} input + {r['output_tokens']:,} output = {r['total_tokens']:,} tokens, "
                  f"{r['reference_rounds']} reference rounds, {r['delivered_reference_rounds']} delivered.")


if __name__ == "__main__":
    main()
