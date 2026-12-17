# Group 15 | Reducing Duplicate Tool Feedback in CodeAct

AIAA4051 · Project 14 · Bo Yu, Junyu Pan and Yichang Liu

This repository contains the experiment runner, configuration and analysis code. The [runner guide](runner/README.md) covers installation and inference. The first live run checks out the pinned [CodeAct source](https://github.com/xingyaoww/code-act/tree/d607f56c9cfe9e8632ebaf65dcaf2b4b7fe1c6f8) from GitHub.

## Check the experiment plan

Run from the repository root with Python 3.12. No GPU or data archive is needed for this check.

```bash
cd runner
python -B -m codeact_baseline.course --split EVAL --conditions A B C_REF --output runs/check --dry-run
```

## Reproduce the report offline

Copy `raw/`, `tokenizer/` and `index.csv` from the separate course submission's `Section5_Reproduction/` into the directory of the same name here. Keep this repository's `SHA256SUMS` and Python files together. The Chinese docstrings change the checksum of `feedback.py`. The default reference check also needs these records.

Use Python 3.12 with assertions enabled. From the submission root run

```sh
cd Section5_Reproduction
python -m pip install -r requirements.txt
python -B reproduce.py
```

The script verifies the input hashes, reads 691 archived runs and regenerates the tables in `results/`. No model, GPU or API is needed after dependency installation. See the [analysis guide](Section5_Reproduction/README.md) for the replay procedure.

| EVAL condition | Correct over three passes of 27 tasks | Total tokens |
|---|---:|---:|
| A · Official output | 57/81 | 988,833 |
| B · Full trace | 66/81 | 1,009,255 |
| C · Line references (C_REF) | 71/81 | 855,356 |

C saved 15.25% of B's tokens. D disables substitution and reuses B. The 81 observations per method cover 27 distinct tasks. A ran separately from the paired B/C service.

## Run new experiments

From the submission root run `cd runner` and `python -B verify_reference.py` to check the three archived full C ablation repeats (job 982829) using only the standard library. For live inference use Linux x86-64, Git, Python 3.12 and libseccomp2. Follow the [runner setup](runner/README.md) for the virtual environment and pinned Qwen3.5-4B service. The upstream license is in runner/vendor. Model weights are separate. See runner/configs for split IDs and budgets and runner/environment for service versions.

After setup, run these examples from runner with a fresh output directory each time.

```bash
C_REF_CONDITIONS="A B C_REF" bash run_c_ref.sh --dry-run EVAL
for r in 1 2 3; do
  C_REF_CONDITIONS=A bash run_c_ref.sh EVAL "runs/a-$r"
  C_REF_CONDITIONS="B C_REF" bash run_c_ref.sh EVAL "runs/bc-$r"
  C_REF_CONDITIONS=C_REF bash run_c_ref.sh DEV "runs/full-$r"
  C_REF_CONDITIONS="B C_REF_SINGLE_LINE C_REF_UNNUMBERED C_REF_NO_SHORTER_RULE" bash run_c_ref.sh DEV "runs/variants-$r"
done
for seed in 4051 4052 4053; do
  C_REF_SAMPLING=1 C_REF_SEED=$seed C_REF_CONDITIONS="B C_REF" bash run_c_ref.sh DEV "runs/sample-$seed"
done
```

These commands use the bundled runner. The full C and variants commands cover the ablation study. To collect a fresh main DEV comparison, run A once and B and C_REF three times each with separate output paths. Historical DEV jobs used different environments. Fresh generations may vary. Use the archived runs for the reported values.

The standalone replay module retains the reported policies. Its checksum was updated after cleanup. All archived input records retain their original hashes.
