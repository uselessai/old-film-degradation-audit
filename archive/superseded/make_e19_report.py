#!/usr/bin/env python3
"""Validate the final E19 artefact and generate deterministic LaTeX macros.

This consumer deliberately accepts only the atomically published directory
``metricas/fair_eval/e19_prefix_vs_window``.  It never reads an E19 staging
directory and never launches evaluation or CUDA work.

Modes
-----
``--write``
    Validate the final artefact and atomically write
    ``elsarticle/generated_e19.tex``.
``--check``
    Validate the final artefact and verify that ``generated_e19.tex`` is
    byte-for-byte current.
``--json``
    Validate the final artefact and print its normalized report as JSON.
``--self-test``
    Exercise checksum, structural, arithmetic, and rendering checks against a
    synthetic temporary artefact.  The real E19 output is not inspected.

All reported deltas are ``window - legacy``.  PSNR/SSIM are higher-is-better;
LPIPS/DISTS are lower-is-better.  The three paired seeds are summarized
descriptively only: this script emits no p-values, confidence intervals,
equivalence decisions, or significance language.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Sequence


PROJECT = Path(__file__).resolve().parents[2]
PAPER = PROJECT / "paper"
FINAL_OUTPUT = PROJECT / "metricas" / "fair_eval" / "e19_prefix_vs_window"
GENERATED_TEX = PAPER / "elsarticle" / "generated_e19.tex"

SEEDS = (2021, 7, 424242)
SEED_TOKENS = {2021: "One", 7: "Two", 424242: "Three"}
METRICS = ("PSNR", "SSIM", "LPIPS", "DISTS")
ARMS = ("legacy", "window")
HIGHER_IS_BETTER = {
    "PSNR": True,
    "SSIM": True,
    "LPIPS": False,
    "DISTS": False,
}
DECIMALS = {"PSNR": 3, "SSIM": 5, "LPIPS": 5, "DISTS": 5}
EXPECTED_CLIPS = 20

PLANNED_ORDER = (
    ("legacy", 2021),
    ("window", 2021),
    ("window", 7),
    ("legacy", 7),
    ("legacy", 424242),
    ("window", 424242),
)
ORDER_INDEX = {key: index for index, key in enumerate(PLANNED_ORDER)}

CELL_FILE = "e19_cell_means.csv"
PAIRED_FILE = "e19_paired_deltas_by_seed.csv"
SUMMARY_FILE = "e19_descriptive_summary.csv"
PROVENANCE_FILE = "e19_evaluation_provenance.json"
MANIFEST_FILE = "SHA256SUMS"

CELL_FIELDS = (
    "arm",
    "seed",
    "order_index",
    "label",
    "metric",
    "mean_over_clips",
    "n_clips",
)
PAIRED_FIELDS = (
    "seed",
    "metric",
    "better_direction",
    "legacy_mean",
    "window_mean",
    "delta_window_minus_legacy",
    "improvement_oriented_delta",
    "descriptive_direction",
)
SUMMARY_FIELDS = (
    "metric",
    "better_direction",
    "n_paired_seeds",
    "mean_delta_window_minus_legacy",
    "sample_sd_delta",
    "median_delta",
    "min_delta",
    "max_delta",
    "mean_improvement_oriented_delta",
    "window_better_seeds",
    "ties",
    "legacy_better_seeds",
    "interpretation_scope",
)

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REL_TOL = 2e-9
ABS_TOL = 5e-12


class ReportError(ValueError):
    """The final E19 artefact does not satisfy its frozen contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_label(arm: str, seed: int) -> str:
    return f"E19_{arm.upper()}_S{seed}"


def canonical_run_name(arm: str, seed: int) -> str:
    return f"e19_{arm}_s{seed}"


def require_plain_file(path: Path) -> None:
    if path.is_symlink():
        raise ReportError(f"symbolic links are not accepted: {path}")
    if not path.is_file() or path.stat().st_size <= 0:
        raise ReportError(f"missing or empty file: {path}")


def validate_manifest(directory: Path) -> dict[str, str]:
    """Validate the exhaustive evaluator-produced ``SHA256SUMS`` manifest."""

    if directory != FINAL_OUTPUT and "e19_report_selftest_" not in str(directory):
        raise ReportError(
            f"refusing non-final E19 directory: {directory}; expected {FINAL_OUTPUT}"
        )
    if directory.is_symlink() or not directory.is_dir():
        raise ReportError(f"final E19 output is not a plain directory: {directory}")

    manifest = directory / MANIFEST_FILE
    require_plain_file(manifest)
    entries: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        manifest.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not raw_line:
            raise ReportError(f"{manifest}:{line_number}: empty manifest line")
        try:
            expected_hash, relative_text = raw_line.split("  ", 1)
        except ValueError as exc:
            raise ReportError(
                f"{manifest}:{line_number}: expected '<sha256>  <relative path>'"
            ) from exc
        if not SHA256_RE.fullmatch(expected_hash):
            raise ReportError(
                f"{manifest}:{line_number}: invalid SHA-256 {expected_hash!r}"
            )
        relative = PurePosixPath(relative_text)
        if (
            relative.is_absolute()
            or relative_text != relative.as_posix()
            or ".." in relative.parts
            or "." in relative.parts
            or relative_text == MANIFEST_FILE
        ):
            raise ReportError(
                f"{manifest}:{line_number}: unsafe or invalid path {relative_text!r}"
            )
        if relative_text in entries:
            raise ReportError(
                f"{manifest}:{line_number}: duplicate path {relative_text!r}"
            )
        entries[relative_text] = expected_hash

    if not entries:
        raise ReportError(f"empty hash manifest: {manifest}")

    actual_files: set[str] = set()
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ReportError(f"symbolic links are not accepted: {path}")
        if path.is_file() and path != manifest:
            actual_files.add(path.relative_to(directory).as_posix())
    listed_files = set(entries)
    if actual_files != listed_files:
        missing = sorted(listed_files - actual_files)
        unlisted = sorted(actual_files - listed_files)
        raise ReportError(
            "SHA256SUMS is not exhaustive: "
            f"listed-but-missing={missing}, present-but-unlisted={unlisted}"
        )

    for relative_text, expected_hash in sorted(entries.items()):
        path = directory.joinpath(*PurePosixPath(relative_text).parts)
        require_plain_file(path)
        observed_hash = sha256_file(path)
        if observed_hash != expected_hash:
            raise ReportError(
                f"checksum mismatch for {relative_text}: "
                f"expected {expected_hash}, observed {observed_hash}"
            )
    return entries


def read_csv_exact(
    path: Path, expected_fields: Sequence[str], expected_rows: int
) -> list[dict[str, str]]:
    require_plain_file(path)
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != tuple(expected_fields):
                raise ReportError(
                    f"{path}: columns {reader.fieldnames!r}; "
                    f"expected {list(expected_fields)!r}"
                )
            rows = list(reader)
    except csv.Error as exc:
        raise ReportError(f"cannot parse CSV {path}: {exc}") from exc
    if len(rows) != expected_rows:
        raise ReportError(
            f"{path}: found {len(rows)} rows, expected exactly {expected_rows}"
        )
    return rows


def parse_int(value: Any, context: str) -> int:
    try:
        parsed = int(str(value))
    except (TypeError, ValueError) as exc:
        raise ReportError(f"{context}: invalid integer {value!r}") from exc
    if str(parsed) != str(value).strip():
        raise ReportError(f"{context}: non-canonical integer {value!r}")
    return parsed


def parse_float(value: Any, context: str) -> float:
    try:
        parsed = float(str(value))
    except (TypeError, ValueError) as exc:
        raise ReportError(f"{context}: invalid number {value!r}") from exc
    if not math.isfinite(parsed):
        raise ReportError(f"{context}: non-finite number {value!r}")
    return parsed


def assert_close(observed: float, expected: float, context: str) -> None:
    if not math.isclose(
        observed, expected, rel_tol=REL_TOL, abs_tol=ABS_TOL
    ):
        raise ReportError(
            f"{context}: observed {observed:.12g}, expected {expected:.12g}"
        )


def expected_direction(metric: str) -> str:
    return "higher" if HIGHER_IS_BETTER[metric] else "lower"


def direction_from_oriented(value: float) -> str:
    if value > 0:
        return "window_better"
    if value < 0:
        return "legacy_better"
    return "tie"


def normalize_cells(
    rows: Sequence[Mapping[str, str]]
) -> tuple[list[dict[str, Any]], dict[tuple[str, int, str], float]]:
    expected_keys = {
        (arm, seed, metric)
        for arm in ARMS
        for seed in SEEDS
        for metric in METRICS
    }
    normalized: dict[tuple[str, int, str], dict[str, Any]] = {}
    means: dict[tuple[str, int, str], float] = {}
    for row_number, row in enumerate(rows, start=2):
        arm = row["arm"]
        seed = parse_int(row["seed"], f"{CELL_FILE}:{row_number}:seed")
        metric = row["metric"]
        key = (arm, seed, metric)
        if key not in expected_keys:
            raise ReportError(f"{CELL_FILE}:{row_number}: unexpected key {key}")
        if key in normalized:
            raise ReportError(f"{CELL_FILE}:{row_number}: duplicate key {key}")
        order_index = parse_int(
            row["order_index"], f"{CELL_FILE}:{row_number}:order_index"
        )
        expected_index = ORDER_INDEX[(arm, seed)]
        if order_index != expected_index:
            raise ReportError(
                f"{CELL_FILE}:{row_number}: order_index={order_index}, "
                f"expected {expected_index} for {(arm, seed)}"
            )
        label = row["label"]
        expected_label = canonical_label(arm, seed)
        if label != expected_label:
            raise ReportError(
                f"{CELL_FILE}:{row_number}: label={label!r}, "
                f"expected {expected_label!r}"
            )
        n_clips = parse_int(row["n_clips"], f"{CELL_FILE}:{row_number}:n_clips")
        if n_clips != EXPECTED_CLIPS:
            raise ReportError(
                f"{CELL_FILE}:{row_number}: n_clips={n_clips}, "
                f"expected {EXPECTED_CLIPS}"
            )
        mean = parse_float(
            row["mean_over_clips"], f"{CELL_FILE}:{row_number}:mean_over_clips"
        )
        item = {
            "arm": arm,
            "seed": seed,
            "order_index": order_index,
            "label": label,
            "metric": metric,
            "mean_over_clips": mean,
            "n_clips": n_clips,
        }
        normalized[key] = item
        means[key] = mean

    if set(normalized) != expected_keys:
        raise ReportError(
            f"{CELL_FILE}: key mismatch; "
            f"missing={sorted(expected_keys - set(normalized))}, "
            f"extra={sorted(set(normalized) - expected_keys)}"
        )
    ordered = [
        normalized[(arm, seed, metric)]
        for arm, seed in PLANNED_ORDER
        for metric in METRICS
    ]
    return ordered, means


def normalize_paired(
    rows: Sequence[Mapping[str, str]],
    means: Mapping[tuple[str, int, str], float],
) -> tuple[list[dict[str, Any]], dict[tuple[int, str], dict[str, Any]]]:
    expected_keys = {(seed, metric) for seed in SEEDS for metric in METRICS}
    normalized: dict[tuple[int, str], dict[str, Any]] = {}
    for row_number, row in enumerate(rows, start=2):
        seed = parse_int(row["seed"], f"{PAIRED_FILE}:{row_number}:seed")
        metric = row["metric"]
        key = (seed, metric)
        if key not in expected_keys:
            raise ReportError(f"{PAIRED_FILE}:{row_number}: unexpected key {key}")
        if key in normalized:
            raise ReportError(f"{PAIRED_FILE}:{row_number}: duplicate key {key}")
        better_direction = row["better_direction"]
        if better_direction != expected_direction(metric):
            raise ReportError(
                f"{PAIRED_FILE}:{row_number}: better_direction="
                f"{better_direction!r}, expected {expected_direction(metric)!r}"
            )
        legacy = parse_float(
            row["legacy_mean"], f"{PAIRED_FILE}:{row_number}:legacy_mean"
        )
        window = parse_float(
            row["window_mean"], f"{PAIRED_FILE}:{row_number}:window_mean"
        )
        raw_delta = parse_float(
            row["delta_window_minus_legacy"],
            f"{PAIRED_FILE}:{row_number}:delta_window_minus_legacy",
        )
        oriented_delta = parse_float(
            row["improvement_oriented_delta"],
            f"{PAIRED_FILE}:{row_number}:improvement_oriented_delta",
        )
        assert_close(
            legacy,
            means[("legacy", seed, metric)],
            f"{PAIRED_FILE}:{row_number}: legacy/cell consistency",
        )
        assert_close(
            window,
            means[("window", seed, metric)],
            f"{PAIRED_FILE}:{row_number}: window/cell consistency",
        )
        expected_raw = window - legacy
        expected_oriented = (
            expected_raw if HIGHER_IS_BETTER[metric] else -expected_raw
        )
        assert_close(
            raw_delta,
            expected_raw,
            f"{PAIRED_FILE}:{row_number}: raw delta",
        )
        assert_close(
            oriented_delta,
            expected_oriented,
            f"{PAIRED_FILE}:{row_number}: oriented delta",
        )
        descriptive_direction = row["descriptive_direction"]
        expected_descriptive = direction_from_oriented(oriented_delta)
        if descriptive_direction != expected_descriptive:
            raise ReportError(
                f"{PAIRED_FILE}:{row_number}: descriptive_direction="
                f"{descriptive_direction!r}, expected {expected_descriptive!r}"
            )
        normalized[key] = {
            "seed": seed,
            "metric": metric,
            "better_direction": better_direction,
            "legacy_mean": legacy,
            "window_mean": window,
            "delta_window_minus_legacy": raw_delta,
            "improvement_oriented_delta": oriented_delta,
            "descriptive_direction": descriptive_direction,
        }

    if set(normalized) != expected_keys:
        raise ReportError(
            f"{PAIRED_FILE}: key mismatch; "
            f"missing={sorted(expected_keys - set(normalized))}, "
            f"extra={sorted(set(normalized) - expected_keys)}"
        )
    ordered = [
        normalized[(seed, metric)] for seed in SEEDS for metric in METRICS
    ]
    return ordered, normalized


def normalize_summary(
    rows: Sequence[Mapping[str, str]],
    paired: Mapping[tuple[int, str], Mapping[str, Any]],
) -> list[dict[str, Any]]:
    normalized: dict[str, dict[str, Any]] = {}
    for row_number, row in enumerate(rows, start=2):
        metric = row["metric"]
        if metric not in METRICS:
            raise ReportError(
                f"{SUMMARY_FILE}:{row_number}: unexpected metric {metric!r}"
            )
        if metric in normalized:
            raise ReportError(
                f"{SUMMARY_FILE}:{row_number}: duplicate metric {metric!r}"
            )
        if row["better_direction"] != expected_direction(metric):
            raise ReportError(
                f"{SUMMARY_FILE}:{row_number}: invalid better_direction "
                f"{row['better_direction']!r}"
            )
        n_paired = parse_int(
            row["n_paired_seeds"],
            f"{SUMMARY_FILE}:{row_number}:n_paired_seeds",
        )
        if n_paired != len(SEEDS):
            raise ReportError(
                f"{SUMMARY_FILE}:{row_number}: n_paired_seeds={n_paired}, "
                f"expected {len(SEEDS)}"
            )
        scope = row["interpretation_scope"]
        if scope != "descriptive_only_no_inference":
            raise ReportError(
                f"{SUMMARY_FILE}:{row_number}: invalid interpretation_scope "
                f"{scope!r}"
            )

        numeric_fields = (
            "mean_delta_window_minus_legacy",
            "sample_sd_delta",
            "median_delta",
            "min_delta",
            "max_delta",
            "mean_improvement_oriented_delta",
        )
        numeric = {
            field: parse_float(
                row[field], f"{SUMMARY_FILE}:{row_number}:{field}"
            )
            for field in numeric_fields
        }
        counts = {
            field: parse_int(row[field], f"{SUMMARY_FILE}:{row_number}:{field}")
            for field in (
                "window_better_seeds",
                "ties",
                "legacy_better_seeds",
            )
        }
        if sum(counts.values()) != len(SEEDS):
            raise ReportError(
                f"{SUMMARY_FILE}:{row_number}: direction counts sum to "
                f"{sum(counts.values())}, expected {len(SEEDS)}"
            )

        raw = [
            float(paired[(seed, metric)]["delta_window_minus_legacy"])
            for seed in SEEDS
        ]
        oriented = [
            float(paired[(seed, metric)]["improvement_oriented_delta"])
            for seed in SEEDS
        ]
        recomputed = {
            "mean_delta_window_minus_legacy": statistics.fmean(raw),
            "sample_sd_delta": statistics.stdev(raw),
            "median_delta": statistics.median(raw),
            "min_delta": min(raw),
            "max_delta": max(raw),
            "mean_improvement_oriented_delta": statistics.fmean(oriented),
        }
        for field, expected in recomputed.items():
            assert_close(
                numeric[field],
                expected,
                f"{SUMMARY_FILE}:{row_number}:{field}",
            )
        expected_counts = {
            "window_better_seeds": sum(value > 0 for value in oriented),
            "ties": sum(value == 0 for value in oriented),
            "legacy_better_seeds": sum(value < 0 for value in oriented),
        }
        if counts != expected_counts:
            raise ReportError(
                f"{SUMMARY_FILE}:{row_number}: direction counts {counts}, "
                f"expected {expected_counts}"
            )
        normalized[metric] = {
            "metric": metric,
            "better_direction": row["better_direction"],
            "n_paired_seeds": n_paired,
            **numeric,
            **counts,
            "interpretation_scope": scope,
        }

    if set(normalized) != set(METRICS):
        raise ReportError(
            f"{SUMMARY_FILE}: metric mismatch; "
            f"missing={sorted(set(METRICS) - set(normalized))}, "
            f"extra={sorted(set(normalized) - set(METRICS))}"
        )
    return [normalized[metric] for metric in METRICS]


def load_provenance(directory: Path) -> dict[str, Any]:
    path = directory / PROVENANCE_FILE
    require_plain_file(path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReportError(f"invalid JSON provenance {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise ReportError(f"{path}: top-level provenance must be an object")
    if document.get("schema") != "e19-evaluation-v1":
        raise ReportError(
            f"{path}: schema={document.get('schema')!r}, "
            "expected 'e19-evaluation-v1'"
        )
    if document.get("input_hashes_unchanged_after_evaluation") is not True:
        raise ReportError(
            f"{path}: input_hashes_unchanged_after_evaluation is not true"
        )
    expected_derived = {
        "cell_means": CELL_FILE,
        "paired_seed_deltas": PAIRED_FILE,
        "descriptive_summary": SUMMARY_FILE,
    }
    if document.get("derived_outputs") != expected_derived:
        raise ReportError(
            f"{path}: derived_outputs={document.get('derived_outputs')!r}, "
            f"expected {expected_derived!r}"
        )

    scope = document.get("statistical_scope")
    if not isinstance(scope, dict):
        raise ReportError(f"{path}: missing statistical_scope object")
    expected_scope = {
        "unit": "seed",
        "paired_seeds": list(SEEDS),
        "delta_definition": "window_minus_legacy",
        "primary_metric": "LPIPS",
        "inferential_tests": None,
        "confidence_intervals": None,
        "equivalence_claim": None,
    }
    for key, expected in expected_scope.items():
        if scope.get(key) != expected:
            raise ReportError(
                f"{path}: statistical_scope.{key}={scope.get(key)!r}, "
                f"expected {expected!r}"
            )

    metric_files = document.get("metric_files")
    if not isinstance(metric_files, dict):
        raise ReportError(f"{path}: missing metric_files object")
    expected_runs = {
        canonical_run_name(arm, seed): (
            canonical_label(arm, seed),
            f"per_cell_rtn__{canonical_label(arm, seed)}.csv",
        )
        for arm in ARMS
        for seed in SEEDS
    }
    if set(metric_files) != set(expected_runs):
        raise ReportError(
            f"{path}: metric_files keys differ; "
            f"missing={sorted(set(expected_runs) - set(metric_files))}, "
            f"extra={sorted(set(metric_files) - set(expected_runs))}"
        )
    for run_name, (label, relative) in expected_runs.items():
        record = metric_files[run_name]
        if not isinstance(record, dict):
            raise ReportError(f"{path}: metric_files.{run_name} is not an object")
        if record.get("label") != label or record.get("path") != relative:
            raise ReportError(
                f"{path}: invalid metric_files.{run_name}={record!r}"
            )
        if record.get("n_clips") != EXPECTED_CLIPS:
            raise ReportError(
                f"{path}: metric_files.{run_name}.n_clips="
                f"{record.get('n_clips')!r}, expected {EXPECTED_CLIPS}"
            )
        require_plain_file(directory / relative)
    return document


def load_report(directory: Path) -> dict[str, Any]:
    manifest_entries = validate_manifest(directory)
    required_manifest_paths = {
        CELL_FILE,
        PAIRED_FILE,
        SUMMARY_FILE,
        PROVENANCE_FILE,
    }
    if not required_manifest_paths.issubset(manifest_entries):
        raise ReportError(
            "SHA256SUMS omits required report files: "
            f"{sorted(required_manifest_paths - set(manifest_entries))}"
        )

    cell_raw = read_csv_exact(directory / CELL_FILE, CELL_FIELDS, 24)
    paired_raw = read_csv_exact(directory / PAIRED_FILE, PAIRED_FIELDS, 12)
    summary_raw = read_csv_exact(directory / SUMMARY_FILE, SUMMARY_FIELDS, 4)
    cells, means = normalize_cells(cell_raw)
    paired_rows, paired = normalize_paired(paired_raw, means)
    summary_rows = normalize_summary(summary_raw, paired)
    provenance = load_provenance(directory)

    return {
        "schema": "generated-e19-report-v1",
        "source": "metricas/fair_eval/e19_prefix_vs_window",
        "manifest_sha256": sha256_file(directory / MANIFEST_FILE),
        "provenance_sha256": sha256_file(directory / PROVENANCE_FILE),
        "row_counts": {
            "cell_means": len(cells),
            "paired_seed_deltas": len(paired_rows),
            "descriptive_summary": len(summary_rows),
        },
        "seeds": list(SEEDS),
        "metrics": list(METRICS),
        "clips_per_cell": EXPECTED_CLIPS,
        "primary_metric": provenance["statistical_scope"]["primary_metric"],
        "delta_definition": "window_minus_legacy",
        "inference_scope": "descriptive_only_no_inference",
        "cell_means": cells,
        "paired_seed_deltas": paired_rows,
        "descriptive_summary": summary_rows,
    }


def clean_zero(value: float, decimals: int) -> float:
    return 0.0 if abs(value) < 0.5 * 10 ** (-decimals) else value


def format_metric(metric: str, value: float, *, signed: bool = False) -> str:
    decimals = DECIMALS[metric]
    value = clean_zero(value, decimals)
    prefix = "+" if signed else ""
    return f"{value:{prefix}.{decimals}f}"


def human_direction(value: str) -> str:
    return {
        "window_better": "window better",
        "legacy_better": "legacy better",
        "tie": "tie",
    }[value]


def render_tex(report: Mapping[str, Any]) -> str:
    summaries = {
        row["metric"]: row for row in report["descriptive_summary"]
    }
    paired = {
        (row["seed"], row["metric"]): row
        for row in report["paired_seed_deltas"]
    }
    lines = [
        "% GENERATED by scripts/make_e19_report.py --- do not edit by hand.",
        (
            "% source: metricas/fair_eval/e19_prefix_vs_window/SHA256SUMS "
            f"sha256 {report['manifest_sha256']}"
        ),
        "% delta convention: window minus legacy; descriptive only.",
        rf"\newcommand{{\eNineteenManifestSHA}}{{{report['manifest_sha256']}}}",
        rf"\newcommand{{\eNineteenProvenanceSHA}}{{{report['provenance_sha256']}}}",
        rf"\newcommand{{\eNineteenSeeds}}{{{len(SEEDS)}}}",
        r"\newcommand{\eNineteenSeedList}{2021, 7, and 424242}",
        rf"\newcommand{{\eNineteenMetrics}}{{{len(METRICS)}}}",
        rf"\newcommand{{\eNineteenCellMeans}}{{{report['row_counts']['cell_means']}}}",
        rf"\newcommand{{\eNineteenPairedDeltas}}{{{report['row_counts']['paired_seed_deltas']}}}",
        rf"\newcommand{{\eNineteenSummaryMetrics}}{{{report['row_counts']['descriptive_summary']}}}",
        rf"\newcommand{{\eNineteenClipsPerCell}}{{{report['clips_per_cell']}}}",
        rf"\newcommand{{\eNineteenPrimaryMetric}}{{{report['primary_metric']}}}",
    ]
    for index, seed in enumerate(SEEDS, start=1):
        token = SEED_TOKENS[seed]
        lines.append(rf"\newcommand{{\eNineteenSeed{token}}}{{{seed}}}")
        if index > len(SEEDS):  # pragma: no cover - defensive only
            raise AssertionError("unreachable seed index")

    for metric in METRICS:
        row = summaries[metric]
        lines.extend(
            [
                rf"\newcommand{{\eNineteenMeanDelta{metric}}}{{{format_metric(metric, row['mean_delta_window_minus_legacy'], signed=True)}}}",
                rf"\newcommand{{\eNineteenSDDelta{metric}}}{{{format_metric(metric, row['sample_sd_delta'])}}}",
                rf"\newcommand{{\eNineteenMedianDelta{metric}}}{{{format_metric(metric, row['median_delta'], signed=True)}}}",
                rf"\newcommand{{\eNineteenMinDelta{metric}}}{{{format_metric(metric, row['min_delta'], signed=True)}}}",
                rf"\newcommand{{\eNineteenMaxDelta{metric}}}{{{format_metric(metric, row['max_delta'], signed=True)}}}",
                rf"\newcommand{{\eNineteenMeanImprovement{metric}}}{{{format_metric(metric, row['mean_improvement_oriented_delta'], signed=True)}}}",
                rf"\newcommand{{\eNineteenWindowBetter{metric}}}{{{row['window_better_seeds']}}}",
                rf"\newcommand{{\eNineteenLegacyBetter{metric}}}{{{row['legacy_better_seeds']}}}",
                rf"\newcommand{{\eNineteenTies{metric}}}{{{row['ties']}}}",
            ]
        )
        for seed in SEEDS:
            token = SEED_TOKENS[seed]
            seed_row = paired[(seed, metric)]
            lines.extend(
                [
                    rf"\newcommand{{\eNineteenDelta{token}{metric}}}{{{format_metric(metric, seed_row['delta_window_minus_legacy'], signed=True)}}}",
                    rf"\newcommand{{\eNineteenDirection{token}{metric}}}{{{human_direction(seed_row['descriptive_direction'])}}}",
                ]
            )

    lines.append(r"\newcommand{\eNineteenSummaryRows}{%")
    for metric in METRICS:
        row = summaries[metric]
        lines.append(
            "  "
            + rf"{metric} & {row['better_direction']} & "
            + rf"{format_metric(metric, row['mean_delta_window_minus_legacy'], signed=True)} & "
            + rf"{format_metric(metric, row['sample_sd_delta'])} & "
            + rf"{format_metric(metric, row['median_delta'], signed=True)} & "
            + rf"[{format_metric(metric, row['min_delta'], signed=True)}, "
            + rf"{format_metric(metric, row['max_delta'], signed=True)}] & "
            + rf"{row['window_better_seeds']}/"
            + rf"{row['legacy_better_seeds']}/{row['ties']} \\"
        )
    lines.append("}")

    lines.append(r"\newcommand{\eNineteenSeedRows}{%")
    for seed in SEEDS:
        for metric in METRICS:
            row = paired[(seed, metric)]
            lines.append(
                "  "
                + rf"{seed} & {metric} & "
                + rf"{format_metric(metric, row['legacy_mean'])} & "
                + rf"{format_metric(metric, row['window_mean'])} & "
                + rf"{format_metric(metric, row['delta_window_minus_legacy'], signed=True)} & "
                + rf"{human_direction(row['descriptive_direction'])} \\"
            )
    lines.append("}")
    return "\n".join(lines) + "\n"


def atomic_write(path: Path, content: str) -> None:
    if not path.parent.is_dir():
        raise ReportError(f"output parent does not exist: {path.parent}")
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: f"{value:.12g}" if isinstance(value, float) else value
                    for field, value in row.items()
                }
            )


def synthetic_tables() -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
]:
    means: dict[tuple[str, int], dict[str, float]] = {}
    for seed_index, seed in enumerate(SEEDS):
        legacy = {
            "PSNR": 20.0 + 0.2 * seed_index,
            "SSIM": 0.60 + 0.01 * seed_index,
            "LPIPS": 0.300 + 0.005 * seed_index,
            "DISTS": 0.200 + 0.004 * seed_index,
        }
        changes = {
            "PSNR": (0.20, -0.10, 0.05)[seed_index],
            "SSIM": (0.010, 0.000, -0.005)[seed_index],
            "LPIPS": (-0.020, 0.010, -0.005)[seed_index],
            "DISTS": (-0.010, 0.005, 0.000)[seed_index],
        }
        means[("legacy", seed)] = legacy
        means[("window", seed)] = {
            metric: legacy[metric] + changes[metric] for metric in METRICS
        }

    cells: list[dict[str, Any]] = []
    for order_index, (arm, seed) in enumerate(PLANNED_ORDER):
        for metric in METRICS:
            cells.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "order_index": order_index,
                    "label": canonical_label(arm, seed),
                    "metric": metric,
                    "mean_over_clips": means[(arm, seed)][metric],
                    "n_clips": EXPECTED_CLIPS,
                }
            )

    paired: list[dict[str, Any]] = []
    for seed in SEEDS:
        for metric in METRICS:
            legacy = means[("legacy", seed)][metric]
            window = means[("window", seed)][metric]
            raw = window - legacy
            oriented = raw if HIGHER_IS_BETTER[metric] else -raw
            paired.append(
                {
                    "seed": seed,
                    "metric": metric,
                    "better_direction": expected_direction(metric),
                    "legacy_mean": legacy,
                    "window_mean": window,
                    "delta_window_minus_legacy": raw,
                    "improvement_oriented_delta": oriented,
                    "descriptive_direction": direction_from_oriented(oriented),
                }
            )

    summary: list[dict[str, Any]] = []
    for metric in METRICS:
        metric_rows = [row for row in paired if row["metric"] == metric]
        raw = [float(row["delta_window_minus_legacy"]) for row in metric_rows]
        oriented = [
            float(row["improvement_oriented_delta"]) for row in metric_rows
        ]
        summary.append(
            {
                "metric": metric,
                "better_direction": expected_direction(metric),
                "n_paired_seeds": len(SEEDS),
                "mean_delta_window_minus_legacy": statistics.fmean(raw),
                "sample_sd_delta": statistics.stdev(raw),
                "median_delta": statistics.median(raw),
                "min_delta": min(raw),
                "max_delta": max(raw),
                "mean_improvement_oriented_delta": statistics.fmean(oriented),
                "window_better_seeds": sum(value > 0 for value in oriented),
                "ties": sum(value == 0 for value in oriented),
                "legacy_better_seeds": sum(value < 0 for value in oriented),
                "interpretation_scope": "descriptive_only_no_inference",
            }
        )
    return cells, paired, summary


def write_synthetic_artifact(directory: Path) -> None:
    cells, paired, summary = synthetic_tables()
    write_csv(directory / CELL_FILE, CELL_FIELDS, cells)
    write_csv(directory / PAIRED_FILE, PAIRED_FIELDS, paired)
    write_csv(directory / SUMMARY_FILE, SUMMARY_FIELDS, summary)

    metric_files: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        for seed in SEEDS:
            label = canonical_label(arm, seed)
            relative = f"per_cell_rtn__{label}.csv"
            (directory / relative).write_text(
                "clip,PSNR,SSIM,LPIPS,DISTS\n"
                "synthetic,20,0.6,0.3,0.2\n",
                encoding="utf-8",
            )
            metric_files[canonical_run_name(arm, seed)] = {
                "label": label,
                "path": relative,
                "n_clips": EXPECTED_CLIPS,
            }

    provenance = {
        "schema": "e19-evaluation-v1",
        "input_hashes_unchanged_after_evaluation": True,
        "metric_files": metric_files,
        "derived_outputs": {
            "cell_means": CELL_FILE,
            "paired_seed_deltas": PAIRED_FILE,
            "descriptive_summary": SUMMARY_FILE,
        },
        "statistical_scope": {
            "unit": "seed",
            "paired_seeds": list(SEEDS),
            "delta_definition": "window_minus_legacy",
            "primary_metric": "LPIPS",
            "inferential_tests": None,
            "confidence_intervals": None,
            "equivalence_claim": None,
            "note": "synthetic self-test; descriptive only",
        },
    }
    (directory / PROVENANCE_FILE).write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_synthetic_manifest(directory)


def write_synthetic_manifest(directory: Path) -> None:
    manifest = directory / MANIFEST_FILE
    files = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path != manifest
    )
    manifest.write_text(
        "".join(
            f"{sha256_file(path)}  {path.relative_to(directory).as_posix()}\n"
            for path in files
        ),
        encoding="utf-8",
    )


def expect_error(action: Any, phrase: str) -> None:
    try:
        action()
    except ReportError as exc:
        if phrase not in str(exc):
            raise AssertionError(
                f"expected error containing {phrase!r}, got {exc!r}"
            ) from exc
    else:
        raise AssertionError(f"expected ReportError containing {phrase!r}")


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="e19_report_selftest_") as temporary:
        root = Path(temporary)
        write_synthetic_artifact(root)
        report = load_report(root)
        assert report["row_counts"] == {
            "cell_means": 24,
            "paired_seed_deltas": 12,
            "descriptive_summary": 4,
        }
        first = render_tex(report)
        second = render_tex(load_report(root))
        assert first == second
        assert r"\newcommand{\eNineteenSummaryRows}" in first
        assert r"\newcommand{\eNineteenSeedRows}" in first

        generated = root / "generated_e19.tex"
        atomic_write(generated, first)
        assert generated.read_text(encoding="utf-8") == first
        generated.unlink()

        summary_path = root / SUMMARY_FILE
        original_summary = summary_path.read_text(encoding="utf-8")
        summary_path.write_text(original_summary + "# tamper\n", encoding="utf-8")
        expect_error(lambda: load_report(root), "checksum mismatch")
        summary_path.write_text(original_summary, encoding="utf-8")
        write_synthetic_manifest(root)

        cell_path = root / CELL_FILE
        cell_rows = read_csv_exact(cell_path, CELL_FIELDS, 24)
        write_csv(cell_path, CELL_FIELDS, cell_rows[:-1])
        write_synthetic_manifest(root)
        expect_error(lambda: load_report(root), "expected exactly 24")

    print(
        "[OK] make_e19_report synthetic self-test passed: "
        "hashes, 24/12/4 structure, arithmetic, rendering, and atomic write."
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--json", action="store_true")
    modes.add_argument("--self-test", action="store_true")
    arguments = parser.parse_args(argv)

    if arguments.self_test:
        return run_self_test()

    try:
        report = load_report(FINAL_OUTPUT)
        expected_tex = render_tex(report)
        if arguments.json:
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0
        if arguments.write:
            atomic_write(GENERATED_TEX, expected_tex)
            print(
                f"[OK] wrote {GENERATED_TEX} from verified E19 artefact "
                f"{report['manifest_sha256'][:16]}."
            )
            return 0
        if arguments.check:
            if not GENERATED_TEX.is_file():
                print(
                    f"[NOT READY] missing generated file: {GENERATED_TEX}",
                    file=sys.stderr,
                )
                return 1
            observed = GENERATED_TEX.read_text(encoding="utf-8")
            if observed != expected_tex:
                print(
                    f"[NOT READY] {GENERATED_TEX} is stale; run --write.",
                    file=sys.stderr,
                )
                return 1
            print(
                f"[OK] {GENERATED_TEX} matches verified E19 artefact "
                f"{report['manifest_sha256'][:16]}."
            )
            return 0
    except (OSError, ReportError) as exc:
        print(f"[INVALID E19 ARTEFACT] {exc}", file=sys.stderr)
        return 2
    return 64


if __name__ == "__main__":
    raise SystemExit(main())
