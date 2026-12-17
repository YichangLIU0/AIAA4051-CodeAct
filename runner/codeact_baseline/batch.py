"""Validate the task split before starting an experiment."""
from .upstream import OFFICIAL_COMMIT


def validate_manifest(manifest, split, official_ids, *, allow_evaluation=False):
    if manifest.get("official_commit") != OFFICIAL_COMMIT:
        raise ValueError("Task manifest must name the pinned official commit")
    splits = manifest.get("splits", {})
    if manifest.get("manifest_type") == "course_subset":
        if manifest.get("course_task_ids_confirmed") is not True:
            raise ValueError("Course task IDs are not released/confirmed; fill the exact course list before running")
        if set(splits) != {"development", "evaluation"}:
            raise ValueError("Course manifest requires development and evaluation splits")
        if len(splits["development"]) != 16 or len(splits["evaluation"]) != 27:
            raise ValueError("Course manifest requires exactly 16 development and 27 evaluation IDs")
    elif manifest.get("manifest_type") == "smoke_subset":
        if set(splits) != {"smoke"}:
            raise ValueError("Smoke manifests must use only the smoke split")
    elif manifest.get("manifest_type") == "benchmark_full":
        if set(splits) != {"benchmark"}:
            raise ValueError("Full benchmark manifests must use the benchmark split")
    else:
        raise ValueError("Unknown manifest_type")
    all_ids = []
    for entries in splits.values():
        if not isinstance(entries, list) or any(not isinstance(task_id, str) for task_id in entries):
            raise ValueError("Task IDs must be lists of strings")
        all_ids.extend(entries)
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Duplicate task IDs or overlap between development and evaluation")
    if set(all_ids) - set(official_ids):
        raise ValueError("Unknown official task IDs: " + ", ".join(sorted(set(all_ids) - set(official_ids))))
    if manifest.get("manifest_type") == "benchmark_full" and set(all_ids) != set(official_ids):
        raise ValueError("Full benchmark manifest must cover every official task exactly once")
    if split == "evaluation" and not allow_evaluation:
        raise ValueError("Evaluation is reserved until final A/B/C/D settings are frozen; this entry point runs development or smoke only")
    if split not in splits or not splits[split]:
        raise ValueError("Selected split is absent or empty: " + split)
    return splits[split]
