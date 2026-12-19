#!/usr/bin/env bash
# Fail-closed verifier for the files that this public release actually contains.
# CPU only; no monorepo, GPU, network, source frames, checkpoints or inference
# images are required.
set -euo pipefail

RELEASE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

if ! command -v python3 >/dev/null 2>&1; then
  echo "[FAIL] python3 is required" >&2
  exit 64
fi

exec python3 - "$RELEASE_ROOT" <<'PY'
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import runpy
import statistics
import sys
from pathlib import Path, PurePosixPath


ROOT = Path(sys.argv[1]).resolve()

#: The version this tree is. The git tag must be "v" + this string.
RELEASE_VERSION = "1.3.2"
E19 = ROOT / "data" / "e19"
ERRORS: list[str] = []
PASSES: list[str] = []
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def fail(message: str) -> None:
    ERRORS.append(message)


def passed(message: str) -> None:
    PASSES.append(message)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_relative(name: str) -> bool:
    pure = PurePosixPath(name)
    return (
        bool(name)
        and "\\" not in name
        and not pure.is_absolute()
        and all(part not in ("", ".", "..") for part in pure.parts)
    )


def read_hash_manifest(path: Path) -> dict[str, str]:
    require(path.is_file() and not path.is_symlink(), f"missing plain manifest: {path}")
    rows: dict[str, str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        require(match is not None, f"{path}:{number}: malformed SHA-256 row")
        digest, name = match.groups()
        require(safe_relative(name), f"{path}:{number}: unsafe relative path {name!r}")
        require(name not in rows, f"{path}:{number}: duplicate path {name!r}")
        rows[name] = digest
    require(rows, f"empty manifest: {path}")
    return rows


def load_csv(path: Path, fields: tuple[str, ...]) -> list[dict[str, str]]:
    require(path.is_file() and not path.is_symlink(), f"missing plain CSV: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        require(tuple(reader.fieldnames or ()) == fields,
                f"{path}: fields {reader.fieldnames!r}, expected {fields!r}")
        return list(reader)


def finite(value: str, context: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: invalid number {value!r}") from exc
    require(math.isfinite(result), f"{context}: non-finite number")
    return result


def close(actual: float, expected: float, context: str) -> None:
    require(
        math.isclose(actual, expected, rel_tol=2e-9, abs_tol=5e-11),
        f"{context}: {actual!r} != {expected!r}",
    )


def section(label: str, function) -> None:
    try:
        function()
    except Exception as exc:
        fail(f"{label}: {exc}")


def verify_release_version() -> None:
    # Pinned to a literal on purpose: this check exists to FAIL on a version
    # bump, so that CITATION.cff, the changelog, the README release status and
    # the tag are updated in one commit instead of drifting apart. It did not
    # fail loudly enough on 2026-08-10 -- the v1.2.0 release shipped with this
    # file still declaring 0.1.2, so a published deposit described itself as an
    # unpublished working-tree candidate. Hence RELEASE_VERSION below: one
    # place to change, and the tag must match it.
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    require(re.search(rf'^version:\s*["\']{re.escape(RELEASE_VERSION)}["\']\s*$',
                      citation, re.M) is not None,
            f"CITATION.cff does not identify {RELEASE_VERSION}")
    passed(f"release metadata identifies {RELEASE_VERSION}")


def verify_e18() -> None:
    manifest = read_hash_manifest(ROOT / "data" / "AL_matriz_semillas.sha256")
    expected_names = {
        "data/AL_matriz_semillas.csv",
        "data/AL_matriz_semillas_resumen.csv",
    }
    require(set(manifest) == expected_names,
            f"E18 checksum coverage is {sorted(manifest)}, expected {sorted(expected_names)}")
    for name, digest in manifest.items():
        target = ROOT / name
        require(target.is_file() and not target.is_symlink(), f"missing E18 file: {name}")
        require(sha256_file(target) == digest, f"E18 hash mismatch: {name}")

    namespace = runpy.run_path(str(ROOT / "scripts" / "make_noisefloor_table.py"))
    rebuilt = namespace["build"]()
    frozen = json.loads((ROOT / "data" / "noisefloor.json").read_text(encoding="utf-8"))
    require(rebuilt == frozen, "data/noisefloor.json does not equal a fresh E18 derivation")
    require(rebuilt["source_sha256"] == manifest["data/AL_matriz_semillas.csv"],
            "E18 derived source hash disagrees with checksum manifest")
    passed("E18 hashes, matrix shape and derived variability summary")


EXPECTED_RELEASE_FILES = {
    "e19_cell_means.csv",
    "e19_descriptive_summary.csv",
    "e19_paired_deltas_by_seed.csv",
    "per_cell_rtn__E19_LEGACY_S2021.csv",
    "per_cell_rtn__E19_LEGACY_S424242.csv",
    "per_cell_rtn__E19_LEGACY_S7.csv",
    "per_cell_rtn__E19_WINDOW_S2021.csv",
    "per_cell_rtn__E19_WINDOW_S424242.csv",
    "per_cell_rtn__E19_WINDOW_S7.csv",
    "e19_evaluation_provenance.json",
    "e19_preflight_provenance.json",
}


def verify_e19_hashes_and_inventory() -> None:
    release = read_hash_manifest(E19 / "SHA256SUMS.release")
    require(set(release) == EXPECTED_RELEASE_FILES,
            "SHA256SUMS.release does not cover exactly the 11 declared public files")
    for name, digest in release.items():
        target = E19 / name
        require(target.is_file() and not target.is_symlink(),
                f"missing E19 public file: {name}")
        require(sha256_file(target) == digest, f"E19 public hash mismatch: {name}")

    actual_files = {
        path.name for path in E19.iterdir()
        if path.is_file() and not path.is_symlink()
    }
    allowed = EXPECTED_RELEASE_FILES | {
        "README.md",
        "SHA256SUMS.release",
        "SHA256SUMS.full-internal-inventory",
    }
    require(actual_files == allowed,
            f"unexpected E19 directory contents: {sorted(actual_files ^ allowed)}")

    full = read_hash_manifest(E19 / "SHA256SUMS.full-internal-inventory")
    require(len(full) == 10_113, f"full internal inventory has {len(full)} entries")
    require(set(release) <= set(full), "public subset is not contained in full inventory")
    for name, digest in release.items():
        require(full[name] == digest, f"public/full inventory digest mismatch: {name}")

    counts = {
        "inference": sum(name.startswith("inference/") for name in full),
        "per_frame": sum(name.startswith("per_frame_") for name in full),
        "runtime": sum(name.startswith("runtime_") for name in full),
        "infer_log": sum(name.startswith("infer_") for name in full),
        "per_cell": sum(name.startswith("per_cell_") for name in full),
    }
    require(
        counts == {
            "inference": 10_080,
            "per_frame": 6,
            "runtime": 6,
            "infer_log": 6,
            "per_cell": 6,
        },
        f"unexpected full-inventory category counts: {counts}",
    )
    present_inventory = {name for name in full if (E19 / name).is_file()}
    require(present_inventory == EXPECTED_RELEASE_FILES,
            "the public/full inventory overlap is not exactly the 11-file subset")
    require(len(set(full) - set(release)) == 10_102,
            "expected exactly 10,102 inventory-only files")
    passed("E19 public hashes: 11/11")
    passed("E19 full-result inventory metadata: 10,113 unique safe paths")


RUNS = (
    ("legacy", 2021, 0),
    ("window", 2021, 1),
    ("window", 7, 2),
    ("legacy", 7, 3),
    ("legacy", 424242, 4),
    ("window", 424242, 5),
)
METRICS = ("PSNR", "SSIM", "LPIPS", "DISTS")
HIGHER = {"PSNR": True, "SSIM": True, "LPIPS": False, "DISTS": False}
HISTORICAL_CAMPAIGN_HASHES = {
    "e19_evaluate.py":
        "83d2c1ceaf52952760b5cf5ed0882ff40c92275cddfbbf286e8febfac5075d4e",
    "e19_prefix_vs_window.py":
        "51a7ccd1193b23ae616a573efbda7412570539f1d768a88a5668aa81688a083d",
}


def label_for(arm: str, seed: int) -> str:
    return f"E19_{arm.upper()}_S{seed}"


def verify_e19_tables() -> None:
    means: dict[tuple[str, int, str], float] = {}
    expected_clips = {f"{index:03d}" for index in range(20)}
    for arm, seed, _ in RUNS:
        label = label_for(arm, seed)
        rows = load_csv(
            E19 / f"per_cell_rtn__{label}.csv",
            ("clip", *METRICS),
        )
        require(len(rows) == 20, f"{label}: expected 20 per-clip rows")
        require({row["clip"] for row in rows} == expected_clips,
                f"{label}: clip inventory mismatch")
        for metric in METRICS:
            values = [finite(row[metric], f"{label}/{row['clip']}/{metric}") for row in rows]
            means[(arm, seed, metric)] = statistics.fmean(values)

    cell_rows = load_csv(
        E19 / "e19_cell_means.csv",
        ("arm", "seed", "order_index", "label", "metric", "mean_over_clips", "n_clips"),
    )
    require(len(cell_rows) == 24, "e19_cell_means.csv must have 24 rows")
    cell_keys = set()
    order = {(arm, seed): index for arm, seed, index in RUNS}
    for row in cell_rows:
        arm, seed, metric = row["arm"], int(row["seed"]), row["metric"]
        key = (arm, seed, metric)
        require(key not in cell_keys, f"duplicate E19 cell row: {key}")
        cell_keys.add(key)
        require((arm, seed) in order and metric in METRICS, f"unexpected E19 cell: {key}")
        require(int(row["order_index"]) == order[(arm, seed)], f"{key}: order mismatch")
        require(row["label"] == label_for(arm, seed), f"{key}: label mismatch")
        require(int(row["n_clips"]) == 20, f"{key}: n_clips mismatch")
        close(finite(row["mean_over_clips"], f"{key}/mean"), means[key],
              f"{key}/mean over per-clip rows")
    require(cell_keys == set(means), "cell-means key set mismatch")

    paired_rows = load_csv(
        E19 / "e19_paired_deltas_by_seed.csv",
        (
            "seed", "metric", "better_direction", "legacy_mean", "window_mean",
            "delta_window_minus_legacy", "improvement_oriented_delta",
            "descriptive_direction",
        ),
    )
    require(len(paired_rows) == 12, "paired-delta table must have 12 rows")
    deltas: dict[str, dict[int, float]] = {metric: {} for metric in METRICS}
    pair_keys = set()
    for row in paired_rows:
        seed, metric = int(row["seed"]), row["metric"]
        key = (seed, metric)
        require(key not in pair_keys, f"duplicate paired row: {key}")
        pair_keys.add(key)
        require(seed in (2021, 7, 424242) and metric in METRICS,
                f"unexpected paired row: {key}")
        legacy = means[("legacy", seed, metric)]
        window = means[("window", seed, metric)]
        delta = window - legacy
        oriented = delta if HIGHER[metric] else -delta
        direction = (
            "window_better" if oriented > 0
            else "legacy_better" if oriented < 0
            else "tie"
        )
        require(row["better_direction"] == ("higher" if HIGHER[metric] else "lower"),
                f"{key}: better-direction mismatch")
        require(row["descriptive_direction"] == direction, f"{key}: direction mismatch")
        close(finite(row["legacy_mean"], f"{key}/legacy"), legacy, f"{key}/legacy")
        close(finite(row["window_mean"], f"{key}/window"), window, f"{key}/window")
        close(finite(row["delta_window_minus_legacy"], f"{key}/delta"), delta, f"{key}/delta")
        close(finite(row["improvement_oriented_delta"], f"{key}/oriented"),
              oriented, f"{key}/oriented")
        deltas[metric][seed] = delta
    require(len(pair_keys) == 12, "paired key-set mismatch")

    summary_rows = load_csv(
        E19 / "e19_descriptive_summary.csv",
        (
            "metric", "better_direction", "n_paired_seeds",
            "mean_delta_window_minus_legacy", "sample_sd_delta", "median_delta",
            "min_delta", "max_delta", "mean_improvement_oriented_delta",
            "window_better_seeds", "ties", "legacy_better_seeds",
            "interpretation_scope",
        ),
    )
    require(len(summary_rows) == 4, "E19 summary must have four rows")
    require({row["metric"] for row in summary_rows} == set(METRICS),
            "E19 summary metric set mismatch")
    for row in summary_rows:
        metric = row["metric"]
        values = [deltas[metric][seed] for seed in (2021, 7, 424242)]
        oriented = [value if HIGHER[metric] else -value for value in values]
        require(row["better_direction"] == ("higher" if HIGHER[metric] else "lower"),
                f"{metric}: summary better-direction mismatch")
        require(int(row["n_paired_seeds"]) == 3, f"{metric}: paired-seed count mismatch")
        require(row["interpretation_scope"] == "descriptive_only_no_inference",
                f"{metric}: interpretation scope mismatch")
        close(finite(row["mean_delta_window_minus_legacy"], f"{metric}/mean"),
              statistics.fmean(values), f"{metric}/mean")
        close(finite(row["sample_sd_delta"], f"{metric}/sd"),
              statistics.stdev(values), f"{metric}/sd")
        close(finite(row["median_delta"], f"{metric}/median"),
              statistics.median(values), f"{metric}/median")
        close(finite(row["min_delta"], f"{metric}/min"), min(values), f"{metric}/min")
        close(finite(row["max_delta"], f"{metric}/max"), max(values), f"{metric}/max")
        close(finite(row["mean_improvement_oriented_delta"], f"{metric}/oriented"),
              statistics.fmean(oriented), f"{metric}/oriented")
        require(int(row["window_better_seeds"]) == sum(value > 0 for value in oriented),
                f"{metric}: window-better count mismatch")
        require(int(row["ties"]) == sum(value == 0 for value in oriented),
                f"{metric}: tie count mismatch")
        require(int(row["legacy_better_seeds"]) == sum(value < 0 for value in oriented),
                f"{metric}: legacy-better count mismatch")
    passed("E19 per-clip, cell, paired and descriptive-table arithmetic")


def validate_record_manifest(path: Path) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    entries = record.get("files")
    require(isinstance(entries, list), f"{path}: files is not a list")
    require(record.get("n_files") == len(entries), f"{path}: n_files mismatch")
    names: list[str] = []
    digest = hashlib.sha256()
    for index, entry in enumerate(entries):
        require(isinstance(entry, dict), f"{path}: invalid entry {index}")
        name, value = entry.get("path"), entry.get("sha256")
        require(isinstance(name, str) and safe_relative(name),
                f"{path}: unsafe entry path {name!r}")
        require(isinstance(value, str) and SHA256_RE.fullmatch(value) is not None,
                f"{path}: invalid entry digest for {name!r}")
        names.append(name)
        digest.update(name.encode("utf-8"))
        digest.update(value.encode("ascii"))
    require(len(names) == len(set(names)), f"{path}: duplicate manifest path")
    require(names == sorted(names), f"{path}: manifest paths are not sorted")
    require(record.get("manifest_sha256") == digest.hexdigest(),
            f"{path}: aggregate manifest digest mismatch")
    return record


def verify_e19_records() -> None:
    gt = validate_record_manifest(ROOT / "data" / "e19_manifests" / "gt.json")
    lq = validate_record_manifest(ROOT / "data" / "e19_manifests" / "lq.json")
    require(gt["n_files"] == 24_000 and lq["n_files"] == 24_000,
            "E19 training-bank manifest counts must be 24,000 per split")

    for arm, seed, index in RUNS:
        name = f"e19_{arm}_s{seed}"
        first = ROOT / "certificates" / "e19_certificates" / f"{name}.json"
        second = ROOT / "data" / "e19_certificates" / f"{name}.json"
        require(first.is_file() and second.is_file(), f"missing certificate copy: {name}")
        require(first.read_bytes() == second.read_bytes(),
                f"certificate copies disagree: {name}")
        certificate = json.loads(first.read_text(encoding="utf-8"))
        require(certificate.get("_arm") == arm and certificate.get("_seed") == seed,
                f"{name}: arm/seed mismatch")
        require(certificate.get("_order_index") == index, f"{name}: order mismatch")
        expected_window = "FAIL" if arm == "legacy" else "PASS"
        require(certificate.get("_expected_temporal_window") == expected_window,
                f"{name}: expected-window record mismatch")
        require(certificate.get("precomputed_input", {}).get("status") == "PASS",
                f"{name}: precomputed-input gate mismatch")
        require(certificate.get("temporal_window", {}).get("status") == expected_window,
                f"{name}: temporal-window gate mismatch")
        config = ROOT / "configs" / f"{name}.yaml"
        require(config.is_file() and not config.is_symlink(), f"missing config: {name}")
        require(certificate.get("_config", {}).get("sha256") == sha256_file(config),
                f"{name}: config hash disagrees with certificate")
        data = certificate.get("_data", {})
        require(data.get("gt") == gt["manifest_sha256"] and data.get("gt_files") == 24_000,
                f"{name}: GT manifest identity mismatch")
        require(data.get("lq") == lq["manifest_sha256"] and data.get("lq_files") == 24_000,
                f"{name}: LQ manifest identity mismatch")

    preflight = json.loads((E19 / "e19_preflight_provenance.json").read_text())
    evaluation = json.loads((E19 / "e19_evaluation_provenance.json").read_text())
    require(preflight.get("schema") == "e19-strict-fullref-preflight-v1",
            "unexpected E19 preflight schema")
    require(evaluation.get("schema") == "e19-strict-fullref-evaluation-v1"
            and evaluation.get("strict_fullref") is True,
            "unexpected E19 evaluation contract")
    require(evaluation.get("preflight") == preflight,
            "evaluation does not embed the released preflight record")
    frozen_inputs = preflight.get("frozen_inputs", {})
    require(isinstance(frozen_inputs, dict), "preflight frozen_inputs is not a mapping")
    for name, expected_digest in HISTORICAL_CAMPAIGN_HASHES.items():
        matches = [
            digest for path, digest in frozen_inputs.items()
            if path.endswith(f"/paper/scripts/{name}")
        ]
        require(matches == [expected_digest],
                f"strict provenance does not pin the archived {name} bytes")
    scope = evaluation.get("statistical_scope", {})
    require(
        scope.get("unit") == "seed"
        and scope.get("paired_seeds") == [2021, 7, 424242]
        and scope.get("primary_metric") == "LPIPS"
        and scope.get("inferential_tests") is None
        and scope.get("confidence_intervals") is None
        and scope.get("equivalence_claim") is None,
        "E19 statistical-scope record mismatch",
    )
    passed("E19 certificate/config identities and 48,000-entry bank manifests")
    passed("E19 released provenance structure and descriptive-only scope")


def verify_historical_protocol_snapshot() -> None:
    snapshot = ROOT / "archive" / "e19_protocol_snapshot_1.0.2"
    manifest = read_hash_manifest(snapshot / "SHA256SUMS")
    require(len(manifest) == 29, f"historical protocol manifest has {len(manifest)} files")
    for name, digest in manifest.items():
        target = snapshot / name
        require(target.is_file() and not target.is_symlink(),
                f"missing historical protocol file: {name}")
        require(sha256_file(target) == digest,
                f"historical protocol hash mismatch: {name}")
    passed("historical protocol snapshot: 29/29 hashes")


def verify_historical_campaign_source() -> None:
    snapshot = ROOT / "archive" / "e19_campaign_source"
    manifest = read_hash_manifest(snapshot / "SHA256SUMS")
    require(manifest == HISTORICAL_CAMPAIGN_HASHES,
            "historical campaign-source manifest mismatch")
    for name, digest in manifest.items():
        target = snapshot / name
        require(target.is_file() and not target.is_symlink(),
                f"missing historical campaign source: {name}")
        require(sha256_file(target) == digest,
                f"historical campaign-source hash mismatch: {name}")
    passed("historical E19 launcher/evaluator source: 2/2 hashes")


section("release version", verify_release_version)
section("E18 public derivation", verify_e18)
section("E19 public hashes/inventory", verify_e19_hashes_and_inventory)
section("E19 public table arithmetic", verify_e19_tables)
section("E19 public records", verify_e19_records)
section("historical protocol snapshot", verify_historical_protocol_snapshot)
section("historical campaign source", verify_historical_campaign_source)

for message in PASSES:
    print(f"[PASS] {message}")

print(
    "[SCOPE] Verified public bytes and arithmetic only. Omitted checkpoints, "
    "source/test frames, 10,080 inference images, per-frame metrics, runtime "
    "sidecars and logs were not and cannot be verified from this release."
)

if ERRORS:
    for message in ERRORS:
        print(f"[FAIL] {message}", file=sys.stderr)
    print(f"[NOT-READY-PUBLIC] {len(ERRORS)} failure(s).", file=sys.stderr)
    raise SystemExit(2)

print("[READY-PUBLIC] self-contained public-release checks passed.")
PY
