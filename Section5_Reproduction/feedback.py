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
        text = full_trace_feedback(original, events, fmt)
        if condition in REFERENCE_CONDITIONS:
            # 截断后的最后一行可能不完整，不能用于整行匹配。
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
