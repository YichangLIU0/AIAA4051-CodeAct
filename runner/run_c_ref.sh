#!/usr/bin/env bash
# 启动一次实验。读取条件和数据划分，连接已有推理服务或启动本地服务，再调用 course.py。
# 在 runner 目录下运行。若指定输出目录，请使用尚未创建的路径。
set -euo pipefail
usage() {
    cat <<'HELP'
Usage: bash run_c_ref.sh [--dry-run] [DEV|EVAL] [new-output-directory]
DEV is the default. C_REF_SEED and C_REF_CONDITIONS override the seed and condition list.
Set C_REF_SAMPLING=1 to use the paired sampling protocol.
Linux runner: C_REF_PYTHON (default python3), COURSE_REPO (optional checkout)
Running vLLM: CODEACT_API_BASE=http://127.0.0.1:PORT/v1 and optional CODEACT_API_KEY
Start vLLM locally: C_REF_MODEL_DIR=/path/to/pinned-model and optional C_REF_SERVICE_PYTHON
The scored summary is in <new-output-directory>/<split>/summary.json.
HELP
}
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
dry_run=false
if [[ "${1:-}" == --dry-run ]]; then dry_run=true; shift; fi
split="${1:-DEV}"
if [[ $# -gt 2 || ( "$split" != DEV && "$split" != EVAL ) ]]; then usage >&2; exit 2; fi
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
out="${2:-$root/runs/c_ref_${split,,}_$(date -u '+%Y%m%dT%H%M%SZ')-$$}"
if [[ "$out" != /* ]]; then out="$PWD/$out"; fi
cd "$root"
python="${C_REF_PYTHON:-python3}"
repo="${COURSE_REPO:-$root/references/code-act}"
decode_args=()
if [[ -n "${C_REF_SEED:-}" ]]; then decode_args+=(--seed "$C_REF_SEED"); fi
if [[ "${C_REF_SAMPLING:-0}" == 1 ]]; then decode_args+=(--sampling); fi
read -r -a conditions <<< "${C_REF_CONDITIONS:-C_REF}"
course_args=(--repo "$repo" --conditions "${conditions[@]}" --split "$split"
             --output "$out/$split" "${decode_args[@]}")
if "$dry_run"; then
    exec "$python" -m codeact_baseline.course "${course_args[@]}" --dry-run
fi
if [[ -z "${CODEACT_API_BASE:-}" && -z "${C_REF_MODEL_DIR:-}" ]]; then
    echo 'Set C_REF_MODEL_DIR to the pinned checkpoint directory, or CODEACT_API_BASE to a running local vLLM endpoint.' >&2
    exit 2
fi
plan="$("$python" -m codeact_baseline.course "${course_args[@]}" --dry-run)"
seed="$("$python" -Ic 'import json,sys;print(json.load(sys.stdin)["model"]["seed"])' <<< "$plan")"
if [[ -z "${COURSE_REPO:-}" ]]; then "$python" scripts/prepare_upstream.py; fi
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
server_pid=""
finish() {
    rc=$?
    trap - EXIT
    if [[ -n "$server_pid" ]]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    printf 'end_utc=%s\nexit_code=%s\n' "$(date -u +%FT%TZ)" "$rc" >> "$out/run-info.txt"
    exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export PYTHONNOUSERSITE=1
export NO_PROXY="localhost,127.0.0.1,::1${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"
printf 'start_utc=%s\nnode=%s\nslurm_job=%s\nsplit=%s\nconditions=%s\nrequest_seed=%s\n' \
    "$(date -u +%FT%TZ)" "$(hostname)" "${SLURM_JOB_ID:-}" "$split" "${conditions[*]}" "$seed" > "$out/run-info.txt"
"$python" -I -c 'import platform,sys;from importlib.metadata import version;print(platform.platform(),sys.version);print("ipython",version("ipython"),"tqdm",version("tqdm"))' > "$out/runner.txt"
if [[ -z "${CODEACT_API_BASE:-}" ]]; then
    model="$(cd -- "$C_REF_MODEL_DIR" && pwd)"
    (cd -- "$model" && sha256sum -c "$root/environment/model-files.sha256") > "$out/model-verification.txt"
    if [[ -n "${C_REF_SERVICE_WRAPPER:-}" ]]; then
        service=(bash -l "$C_REF_SERVICE_WRAPPER")
    else
        service_python="${C_REF_SERVICE_PYTHON:-$python}"
        service=("$service_python")
        if [[ "$service_python" == */* ]]; then
            export PATH="$(dirname -- "$service_python"):$PATH"
        fi
    fi
    "${service[@]}" -I -c 'import torch,vllm,transformers;print("vLLM",vllm.__version__,"torch",torch.__version__,"CUDA",torch.version.cuda,"transformers",transformers.__version__,"GPU",torch.cuda.get_device_name(0))' > "$out/backend.txt"
    revision="$("$python" -Ic 'import json;print(json.load(open("configs/course-runtime_settings.json"))["model"]["revision"])')"
    port="$("$python" -Ic 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"
    export CODEACT_API_BASE="http://127.0.0.1:$port/v1"
    CODEACT_API_KEY="$("$python" -Ic 'import secrets;print(secrets.token_urlsafe(32))')"
    export CODEACT_API_KEY VLLM_API_KEY="$CODEACT_API_KEY"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
    if [[ "$split" == DEV ]]; then utilization=0.5; threads=2; else utilization=0.65; threads=4; fi
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$threads}" MAX_JOBS="${MAX_JOBS:-$threads}"
    args=(--model "$model" --revision "$revision" --tokenizer-revision "$revision"
          --served-model-name Qwen3.5-4B --host 127.0.0.1 --port "$port" --dtype bfloat16
          --max-model-len 16384 --seed "$seed" --generation-config vllm
          --tensor-parallel-size 1 --max-num-seqs 1 --gpu-memory-utilization "${C_REF_GPU_UTILIZATION:-$utilization}"
          --enforce-eager --no-enable-prefix-caching --language-model-only
          --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking":false}')
    printf '%q ' "${args[@]}" > "$out/server-arguments.txt"
    printf '\n' >> "$out/server-arguments.txt"
    export VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-1440}"
    "${service[@]}" -I -m vllm.entrypoints.openai.api_server "${args[@]}" > "$out/server.log" 2>&1 &
    server_pid=$!
    "$python" -I scripts/hpc3_http_smoke.py --server-pid "$server_pid" --port "$port" --seed "$seed" \
        --timeout "$VLLM_ENGINE_READY_TIMEOUT_S" --output "$out/service-smoke.json"
else
    printf 'service=existing endpoint\n' >> "$out/run-info.txt"
fi
"$python" -u -m codeact_baseline.course "${course_args[@]}" | tee "$out/progress.jsonl"
