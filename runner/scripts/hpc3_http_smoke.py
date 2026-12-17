"""Wait for the job-local model service and record one generation sanity request."""
import argparse
import json
import os
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-pid", type=int, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--seed", type=int, default=4051)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.name != "posix":
        parser.error("Run this helper inside the Linux Slurm job")
    base = f"http://127.0.0.1:{args.port}"
    api_key = os.environ.get("CODEACT_API_KEY", "")
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    started = time.monotonic()
    last_notice = started
    while time.monotonic() - started < args.timeout:
        try:
            os.kill(args.server_pid, 0)
        except ProcessLookupError:
            raise RuntimeError("Model server exited; inspect server.log")
        try:
            with urlopen(base + "/health", timeout=2) as response:
                if response.status == 200:
                    break
        except (URLError, TimeoutError):
            pass
        if time.monotonic() - last_notice >= 15:
            print(f"Waiting for model service: {time.monotonic() - started:.0f}s", flush=True)
            last_notice = time.monotonic()
        time.sleep(1)
    else:
        raise TimeoutError("Model service did not become healthy within the startup timeout")
    startup_seconds = time.monotonic() - started
    with urlopen(Request(base + "/v1/models", headers=headers), timeout=10) as response:
        models = json.load(response)
    assert any(item.get("id") == "Qwen3.5-4B" for item in models["data"]), models
    payload = {"model": "Qwen3.5-4B", "messages": [
        {"role": "user", "content": "Reply with the single word READY."}],
        "temperature": 0, "seed": args.seed, "max_tokens": 64, "stream": False,
        "chat_template_kwargs": {"enable_thinking": False}}
    call_started = time.monotonic()
    request = Request(base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={**headers, "Content-Type": "application/json"})
    with urlopen(request, timeout=120) as response:
        body = json.load(response)
    message = body["choices"][0]["message"]
    assert message.get("content"), body
    assert not message.get("reasoning_content") and not message.get("reasoning"), message
    assert "<think>" not in message["content"], message
    result = {"purpose": "model_service_sanity_not_an_official_task", "model_calls": 1,
              "startup_seconds": startup_seconds,
              "generation_seconds": time.monotonic() - call_started,
              "request": payload, "response": body}
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"service_ready": True, "content": message["content"],
                      "usage": body.get("usage")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
