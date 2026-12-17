"""Exercise the course DEV protocol offline on the same Linux environment."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .course import (CourseAPI, Worker, course_prompt, load_course, run_episode, score_answer,
                     visible_feedback)
from .runner import write_json
from .upstream import DEFAULT_REPO, load_official


class FixtureAPI(CourseAPI):
    def __init__(self, settings, answers, prompt_tokens=300):
        super().__init__("http://127.0.0.1:1/v1", "", settings)
        self.answers = iter(answers)
        self.prompt_tokens = prompt_tokens
        self.payloads = []

    def post(self, path, payload, remaining):
        assert remaining > 0
        if path.endswith("/tokenize"):
            return {"count": self.prompt_tokens, "max_model_len": 16384}
        assert path.endswith("/v1/chat/completions")
        self.payloads.append(payload)
        answer, tokens = next(self.answers)
        return {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": self.prompt_tokens,
                          "completion_tokens": payload["max_tokens"] if tokens is None else tokens}}


def read_turns(folder):
    return [json.loads(line) for line in (folder / "trajectory.jsonl").read_text(encoding="utf-8").splitlines()]


def verify(repo):
    settings, dev = load_course()
    upstream = load_official(repo)
    assert len(dev) == 16 and len(upstream["tasks"]) == 82
    assert all(type(upstream["tasks"][name].expected_output) in (str, int, float) for name in dev)
    mode = upstream["ActionMode"].CODE_AS_ACTION
    decoder = upstream["tasks"]["message_decoder/maximum_value_decoding"]
    travel = upstream["tasks"]["travel_itinerary_planning/cheapest_new_york_trip"]
    assert "Signature: reverse_string(s: str)" in course_prompt(decoder, mode, settings)
    assert "Signature: string_length(s: str)" in course_prompt(decoder, mode, settings)
    assert "Signature: find_flights(from_location: str, to_location: str, date: str)" in course_prompt(travel, mode, settings)
    assert score_answer("2.000001", 2) and not score_answer("2.00000101", 2)
    assert not score_answer("NaN", 2) and not score_answer(None, 2)
    assert score_answer(" A ", "A") and not score_answer("a", "A")
    assert len(visible_feedback("x" * 2100, [], "A", settings)) == 2000
    assert visible_feedback("x" * 2100, [], "A", settings).endswith(settings["truncation_marker"])
    long_value = ("example value " * 8).strip()
    events = [
        {"status": "returned", "tool": "example", "args": [], "kwargs": {}, "return_value": long_value},
        {"status": "returned", "tool": "count", "args": [], "kwargs": {}, "return_value": 5},
    ]
    feedback = visible_feedback(long_value, events, "C_REF", settings)
    assert feedback.count(long_value) == 1 and "[Python output line 1]" in feedback
    assert visible_feedback("5", events[1:], "C_REF", settings) == visible_feedback("5", events[1:], "B", settings)
    with TemporaryDirectory(prefix="codeact-course-fixture-") as temp:
        root = Path(temp)
        api = FixtureAPI(settings, [
            (f"Action:\nprint(reverse_string({long_value[::-1]!r}))", 24),
            ("Answer: 0", 4),
        ])
        run_episode(upstream, decoder, "C_REF", settings, api, root / "compact", repo)
        compact_turns = read_turns(root / "compact")
        compact_feedback = compact_turns[0]["model_visible_feedback"]
        assert "[Python output line 1]" in compact_feedback
        assert compact_turns[1]["model_input"][-1]["content"] == compact_feedback
        code = "for i in range(5):\n    n = maximum_value(i, 0)"
        api = FixtureAPI(settings, [("Action:\n" + code, None)] + [("Thought: continue", None)] * 7 + [("Answer: 0", 4)])
        episode = run_episode(upstream, decoder, "B", settings, api, root / "episode", repo)
        turns = read_turns(root / "episode")
        assert episode["tool_calls"] == 4 and episode["blocked_tool_attempts"] == 1, episode
        assert turns[0]["python_variables"]["n"] == 3
        assert turns[0]["tool_calls"][-1]["status"] == "blocked"
        assert turns[0]["model_visible_feedback"].startswith(settings["full_trace_format"]["prefix"])
        assert turns[1]["model_input"][-1]["content"] == turns[0]["model_visible_feedback"]
        assert [r["max_tokens"] for r in api.payloads] == [384] * 7 + [256, 128]
        assert api.payloads[-1]["messages"][-1]["content"] == settings["final_answer_request"]
        assert all(r["seed"] == 4051 and r["stop"] == "End Action" and r["stop_token_ids"] == [248044, 248046] for r in api.payloads)
        assert not episode["success"] and episode["end_reason"] == "final_answer"
        api = FixtureAPI(settings, [("Action:\nfor i in range(4): maximum_value(i,0)", 8)] * 9)
        result = run_episode(upstream, decoder, "A", settings, api, root / "tool_limit", repo)
        assert result["tool_calls"] == 32 and result["model_calls"] == 9
        assert result["end_reason"] == "final_turn_without_answer"
        assert "tool_calls" not in read_turns(root / "tool_limit")[-1]
        api = FixtureAPI(settings, [], prompt_tokens=16384)
        result = run_episode(upstream, decoder, "A", settings, api, root / "context", repo)
        assert result["end_reason"] == "context_limit" and result["model_calls"] == 0
        with (root / "worker.stderr.log").open("w", encoding="utf-8") as stderr:
            worker = Worker(repo, "web_browsing", settings["limits"], stderr)
            try:
                assert worker.receive()["ready"]
                original = worker.execute("print(view())", 3)["original_feedback"]
                assert "[Web Page Name: /]" in original
                worker.execute("x = 3\nclick_url('/products')", 3)
                assert worker.execute("print(x + 1)", 3)["original_feedback"].strip() == "4"
                assert worker.execute("print('z' * 2100)", 3)["original_feedback"].endswith(settings["truncation_marker"])
                assert not worker.execute("import os", 3)["tool_calls"]
                assert "ValueError" in worker.execute("open('metadata.json')", 3)["original_feedback"]
                assert "TimeoutError" in worker.execute("while True: pass", 0.15)["original_feedback"]
            finally:
                worker.close()
            fresh = Worker(repo, "web_browsing", settings["limits"], stderr)
            try:
                assert fresh.receive()["ready"]
                assert fresh.execute("print(view())", 3)["original_feedback"] == original
                assert "NameError" in fresh.execute("print(x)", 3)["original_feedback"]
            finally:
                fresh.close()
    return {"dev_tasks": len(dev), "planned_AB_runs": len(dev) * 2, "real_model_calls": 0,
            "checks_passed": ["course task split and prompt signatures", "Decimal and string scoring",
                "A/B/C_REF feedback and truncation",
                "per-request settings and reserved final-answer budget",
                "per-block and per-task tool limits", "context limit and no execution in the final turn",
                "state persistence and fresh web/interpreter state", "execution timeout and file restrictions"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.repo.resolve())
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
