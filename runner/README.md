# C_REF 方案与复现

C_REF 是 CodeAct 的执行反馈策略。模型写 Python 动作，runner 收集本轮工具事件和解释器输出，再把反馈作为下一条用户消息发给模型。C_REF 继承 B 的完整工具轨迹。成功返回值已经出现在本轮 Python 输出的连续完整行中时，runner 可以用行号引用代替轨迹中的重复返回值。

## 反馈如何生成

1. 先按 B 生成工具轨迹。工具事件按本轮实际执行顺序编号，保留工具名、位置参数、关键字参数、执行状态以及异常类型和异常消息。Python 输出接在轨迹后。
2. 对每个成功事件，先用返回值的 Python `repr` 在**本轮** Python 输出中匹配。字符串还会用原始字符串尝试匹配。按换行符分行，空格、大小写和行顺序参与比较。只能匹配一行或连续若干完整行。一个动作可以调用多个工具，每个返回值独立判断。
3. 行号从 1 开始。生成 `[Python output line N]` 或 `[Python output lines N-M]`，只有当它比当前显示的返回值更短时才替换，比较单位为字符。其余工具字段和 Python 正文维持原样。短数值如 `82.93` 通常直接保留。
4. 如果原始 Python 输出已经截断，匹配范围只包括截断位置之前确定完整的行。若渲染后的整条引用版反馈仍超过 2,000 字符，回退到 B 的截断规则。没有工具事件时沿用原有反馈。

核心实现见 `codeact_baseline/course.py` 中的 `visible_feedback` 和 `full_trace_feedback`。选择条件的字符串是 `C_REF`。论文 D 复用 B。

## 离线检查

先按项目 README 放入本地实验数据，再在 runner 目录执行 `python -B verify_reference.py`，默认检查论文消融实验中完整 C 的三轮 DEV 记录（作业 982829）。主 DEV 属于另一批实验。全部 691 条记录的复算步骤见上级 README。

## 重新运行

真实工具执行需要 Linux x86-64、Git、Python 3.12 和系统库 libseccomp.so.2（Ubuntu 软件包 `libseccomp2`）。单独建立 runner 环境后，先检查 DEV 计划。

```bash
python3.12 -m venv .venv-runner
.venv-runner/bin/python -m pip install -r requirements-eval.txt
export C_REF_PYTHON="$PWD/.venv-runner/bin/python"
bash run_c_ref.sh --dry-run DEV
```

官方 CodeAct 提交为 `d607f56c9cfe9e8632ebaf65dcaf2b4b7fe1c6f8`。首次运行需要联网，准备脚本会从官方仓库检出固定版本到 `references/code-act`。如需先单独核对真实工具执行与课程运行限制，可执行下面两条命令。第二条使用固定模型回复驱动测试，需要 Linux，无需 GPU。

```bash
"$C_REF_PYTHON" scripts/prepare_upstream.py
"$C_REF_PYTHON" -m codeact_baseline.course_verify --output fixture-report.json
```

### 使用已有模型服务

服务需提供 `/tokenize` 和 `/v1/chat/completions`，模型服务名为 `Qwen3.5-4B`，上下文长度 16,384。把下列地址替换为本机实际端口，服务启用认证时设置 `CODEACT_API_KEY`。

```bash
export CODEACT_API_BASE=http://127.0.0.1:8000/v1
bash run_c_ref.sh DEV runs/dev-reproduction
python verify_reference.py runs/dev-reproduction/DEV
```

运行 EVAL 时，将 split 和输出目录一并切换。输出目录须是一个新目录，便于区分不同实验。

```bash
bash run_c_ref.sh EVAL runs/eval-reproduction
python verify_reference.py runs/eval-reproduction/EVAL
```

### 在本机启动模型

参考服务使用 Qwen/Qwen3.5-4B BF16，模型和 tokenizer revision 均为 `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`。原实验使用 vLLM 0.20.2、Torch 2.11.0+cu129，贪心解码、seed 4051、关闭 thinking 和前缀缓存，并发 1。服务环境需要兼容 CUDA 12.9 的 NVIDIA 驱动。两份 freeze 文件分别固定整套服务依赖，安装命令会按已记录版本逐项安装。DEV 的 Transformers 为 5.13.0，EVAL 为 4.57.6。权重约 9.34 GB，需单独准备。

```bash
python3.12 -m venv .venv-service
.venv-service/bin/python -m pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cu129 -r environment/service-dev.txt
export C_REF_SERVICE_PYTHON="$PWD/.venv-service/bin/python"
export C_REF_MODEL_DIR="$PWD/models/Qwen3.5-4B"
.venv-service/bin/hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir "$C_REF_MODEL_DIR"
unset CODEACT_API_BASE
bash run_c_ref.sh DEV runs/dev-local
```

已有固定版本的权重时可直接设置 `C_REF_MODEL_DIR`。启动脚本会校验权重、tokenizer 和 chat template 的文件哈希。复建 EVAL 服务时使用 `environment/service-eval.txt`。
