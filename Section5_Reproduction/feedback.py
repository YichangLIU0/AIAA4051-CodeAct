# 离线复用论文的反馈规则。与 course.py 保持一致，让回放分析无需启动模型和工具进程。
"""独立保留论文使用的反馈策略，供离线回放。"""
REFERENCE_CONDITIONS = ("C_REF", "C_REF_SINGLE_LINE", "C_REF_UNNUMBERED", "C_REF_NO_SHORTER_RULE")
SUPPORTED_CONDITIONS = ("A", "B", *REFERENCE_CONDITIONS)


def visible_feedback(original, events, condition, settings):
    """A 保留 Python 输出，B 增加完整工具轨迹，C_REF 用行号引用替换重复返回值。"""
    if condition not in SUPPORTED_CONDITIONS:
        raise ValueError(f"Unknown feedback condition: {condition}")
    limit, marker = settings["limits"]["feedback_characters"], settings["truncation_marker"]
    text = original
    if condition != "A" and events:
        fmt = settings["full_trace_format"]
        # 先按 B 生成完整轨迹。引用版若超出字符上限，后面仍可按 B 的规则截断。
        text = full_trace_feedback(original, events, fmt)
        if condition in REFERENCE_CONDITIONS:
            # 截断后的最后一行可能不完整，不能用于整行匹配。
            output = original.split("\n")
            if original.endswith(marker):
                output = original[:-len(marker)].split("\n")[:-1]
            # 三项消融分别限制为单行、去掉行号、允许引用不比原文短。完整 C_REF 使用默认规则。
            compact = full_trace_feedback(original, events, fmt, output,
                                          single_line=condition == "C_REF_SINGLE_LINE",
                                          allow_longer_reference=condition == "C_REF_NO_SHORTER_RULE")
            if len(compact) <= limit:
                # 先按带行号的版本判断是否能放入反馈，再把符合条件的引用改成统一占位符。
                if condition == "C_REF_UNNUMBERED":
                    return full_trace_feedback(original, events, fmt, output, unnumbered=True)
                return compact
    # 为截断标记预留空间。A 和没有工具事件的轮次也受同一字符上限约束。
    if len(text) > limit:
        text = text[:limit - len(marker)] + marker
    return text


def full_trace_feedback(original, events, fmt, output_lines=None, *,
                        single_line=False, unnumbered=False, allow_longer_reference=False):
    trace = []
    # 按实际调用顺序编号。工具序号和下文引用的 Python 输出行号相互独立。
    for index, event in enumerate(events, 1):
        if event["status"] == "returned":
            result = event["return_value"]
            outcome = repr(result)
            if output_lines is not None:
                # 字符串的 repr 带引号并转义换行，print 通常输出原文，因此两种形式都要尝试。
                candidates = (outcome, result) if isinstance(result, str) else (outcome,)
                reference = None
                for candidate in candidates:
                    lines = candidate.split("\n")
                    if single_line and len(lines) != 1:
                        continue
                    # 逐行滑动，要求连续整行完全相同，避免把 5 错配到 1050。每个候选只取首次匹配。
                    for start in range(len(output_lines) - len(lines) + 1):
                        end = start + len(lines)
                        if output_lines[start:end] == lines:
                            # 切片 [start:end] 左闭右开。下标 0、1、2 对应第 1 至 3 行，所以只给 start 加 1。
                            span = f"line {end}" if len(lines) == 1 else f"lines {start + 1}-{end}"
                            marker = f"[Python output {span}]"
                            # 比较字符数以免每次调用分词器。默认保留更短的写法，长度相等时保留原文。
                            # 取消长度限制时允许首次匹配更长，后续候选仍可用更短的引用替换它。
                            if (len(marker) < len(reference or outcome)
                                    or (reference is None and allow_longer_reference)):
                                reference = marker
                            break
                if reference is not None:
                    outcome = "[see Python output]" if unnumbered else reference
        else:
            # 失败或被预算拦截的调用保留异常类型和消息，供模型下一轮修正。
            error = event["exception"]
            outcome = error["type"] + ": " + error["message"]
        # 只替换轨迹里的返回值。工具名、参数、状态和末尾的 Python 输出都保留。
        trace.append(fmt["event"].format(index=index, tool=event["tool"], args_repr=repr(event["args"]),
                     kwargs_repr=repr(event["kwargs"]), execution_status=event["status"], result_or_error=outcome))
    return fmt["prefix"] + "\n".join(trace) + fmt["python_separator"] + original
