> The archived data is distributed separately. Follow the [repository setup](../README.md) before running this analysis.

# Section 5 and Appendices A–D

This directory contains only the reported experiments. Copy this directory alone to reproduce the numerical analysis from the recorded runs.

## Run

Use a Python 3.12 environment. The following commands assume the current directory is Section5_Reproduction.

    python -m pip install -r requirements.txt
    python -B reproduce.py

The second command runs offline and needs no GPU, model weights, API or other project files. It verifies SHA256SUMS, reads index.csv and raw records, and overwrites derived files in results/. Python assertions must be enabled. The tested environment used Python 3.12.13. The tokenizer and chat template come from the local Qwen3.5-4B deployment. feedback.py contains the streamlined full_trace_feedback and visible_feedback functions extracted from codeact_baseline/course.py. Only B and C_REF are used in replay.

## Included records

| Directory under raw | Source | Runs |
|---|---|---:|
| main_EVAL | 14413716 A, 14406201 B and C_REF | 243 |
| main_DEV | course-dev-evidence A and B, course-dev-c2-dedup B, 14406049 B, 14397326 C_REF | 112 |
| ablation_DEV | 982829 C_REF, 982831 B and three variants | 240 |
| extended_DEV/991437 | HPC3 DEV job array 991437, repeats 1–3 map to seeds 4051–4053 | 96 |

A main DEV pass covers 16 tasks. A ran once and B and C ran three times each. EVAL has 27 tasks and three passes per condition. D reuses B without adding observations. Ablation full C and the variants ran in separate jobs. Only the extended study used sampling at T=0.7. The poster's extended chart corresponds to this job. Its conclusion used another comparison and should be disregarded for these data. The pooled saving is 100 × (1 − 462617/537633) = 13.95%.

index.csv maps every included path to its source. The source column is provenance only. Main runs follow the archived independent-runs.csv selection. Each task directory contains the streamlined prediction, offline score and trajectory. The settings files and available logs are retained at repeat level. Split definitions may list both DEV and EVAL task IDs. The sampling directory contains DEV runs only. Smoke tests, exploratory runs and other sampling jobs are excluded.

## Where to check each result

- results/runs.csv contains 691 rows including failures, with task, seed, answer, reference, token counts, calls, timing and raw paths. Counts are checked against per-turn API usage. Correctness comes from offline_score.json.
- results/summary.csv reports pooled and repeat-level scores and costs. results/categories.csv supplies category statistics. D uses B throughout.
- results/pairs.csv and cases.csv give B/C outcomes and one-based first differences. Blank turn fields indicate no observed difference. For Appendix A, open trajectory.jsonl at B_path and C_path and compare tool_calls, original_feedback, model_visible_feedback and parsed actions at the cited turns. Behavioral explanations require reading these traces.
- results/behavior.csv and metrics.json cover Appendix B. Feedback counts use the first differing message per pair. Later code compares all subsequent parsed actions with outer whitespace removed.
- results/tasks.csv gives task savings and leave-one-task-out estimates. metrics.json includes category contributions, timing comparisons, paired bootstrap intervals and fixed-action replay. The bootstrap resamples 27 sorted task IDs 10,000 times with seed 4051. Replay holds generated actions fixed, matches all 532 logged prompt counts and reconstructs B feedback on C paths. b and c count full prompts, bfb and cfb count feedback alone.
- results/extended.csv gives Appendix D by seed. The pooled totals are in summary.csv and metrics.json. Pool token counts before taking the ratio.
- The six EVAL server.log and gpu.txt pairs document device identity and startup memory. They cannot establish peak GPU memory. Elapsed time comes from the original wall_seconds field. This package recomputes results from recorded executions and does not rerun inference or regenerate artwork.
