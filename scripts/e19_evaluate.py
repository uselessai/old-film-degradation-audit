#!/usr/bin/env python
"""Fail-closed evaluation driver for the six-run E19 paired experiment.

This script is deliberately separate from ``e19_prefix_vs_window.py``.  The
training launcher may skip an existing checkpoint, while this evaluator accepts
nothing unless the complete, pre-specified 3-seed x 2-arm campaign can be
reconstructed from disk.

Read-only preflight (safe while training is still in progress)::

    /home/laura/miniconda3/envs/rrtn/bin/python \
      /home/laura/02ImproveData/paper/scripts/e19_evaluate.py --check

Print the exact future call to the same fair evaluator used by E18::

    /home/laura/miniconda3/envs/rrtn/bin/python \
      /home/laura/02ImproveData/paper/scripts/e19_evaluate.py --print-command

Run only after ``--check`` reports READY and the GPU is idle::

    /home/laura/miniconda3/envs/rrtn/bin/python \
      /home/laura/02ImproveData/paper/scripts/e19_evaluate.py --evaluate

``--evaluate`` first freezes hashes of all six configs, certificates,
checkpoints, completion logs, data manifests and relevant code.  It then calls
``herramientas/eval_fair_cross_arch.py`` once, with six ``--extra-cells`` and
``--no-noref``.  Inputs are checked again afterwards; any mutation aborts
publication of the result directory.  Only a private staging/output directory
under ``metricas/fair_eval`` is written.  Training configs, certificates,
checkpoints and logs are never written by this driver.

The statistical unit reported here is the seed.  Once the per-clip metrics
exist, the driver emits one window-minus-legacy delta per seed and a purely
descriptive three-seed summary.  It intentionally emits no p-values,
confidence intervals, equivalence claims or other inferential conclusions.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import yaml
except ImportError as exc:  # pragma: no cover - depends on the selected Python
    raise SystemExit(
        "E19 evaluator requires PyYAML. Use "
        "/home/laura/miniconda3/envs/rrtn/bin/python."
    ) from exc


ROOT = Path("/home/laura/02ImproveData")
PAPER = ROOT / "paper"
RTN = ROOT / "zBringing-Old-Films-Back-to-Life"
PYTHON = Path("/home/laura/miniconda3/envs/rrtn/bin/python")
FAIR_EVALUATOR = ROOT / "herramientas" / "eval_fair_cross_arch.py"
TRAIN_LAUNCHER = PAPER / "scripts" / "e19_prefix_vs_window.py"
SELF = Path(__file__).resolve()

DATA_GT = ROOT / "cross_train_data_20260520_142038" / "rtn" / "GT" / "train"
DATA_LQ = ROOT / "cross_train_data_20260520_142038" / "rtn" / "LQ" / "train"
MANIFEST_DIR = PAPER / "data" / "e19_manifests"
CERTIFICATE_DIR = PAPER / "data" / "e19_certificates"
DEFAULT_OUT = ROOT / "metricas" / "fair_eval" / "e19_prefix_vs_window"

SEEDS = (2021, 7, 424242)
METRICS = ("PSNR", "SSIM", "LPIPS", "DISTS")
HIGHER_IS_BETTER = {"PSNR": True, "SSIM": True, "LPIPS": False, "DISTS": False}
EXPECTED_CLIPS = 20
TARGET_ITERATION = 20_000
COMPLETION_MARKER = "Reached target iteration 20000. Stopping training."

ARMS: dict[str, dict[str, str]] = {
    "legacy": {
        "RTN_FRAME_INDEX": "legacy_prefix",
        "RTN_PRECOMPUTED_LQ": "1",
    },
    "window": {
        "RTN_FRAME_INDEX": "correct_window",
        "RTN_PRECOMPUTED_LQ": "1",
    },
}

# This is the order pre-specified and produced by e19_prefix_vs_window.py for
# seeds [2021, 7, 424242]: alternate which arm goes first within each seed.
PLANNED_ORDER: tuple[tuple[str, int], ...] = (
    ("legacy", 2021),
    ("window", 2021),
    ("window", 7),
    ("legacy", 7),
    ("legacy", 424242),
    ("window", 424242),
)

# Training/evaluation code whose exact working-tree bytes matter to the claim.
# A dirty repository is not silently called clean: the bytes and git status are
# recorded in provenance instead.
CODE_PATHS: tuple[Path, ...] = (
    SELF,
    TRAIN_LAUNCHER,
    FAIR_EVALUATOR,
    ROOT / "herramientas" / "eval_fair_testset.py",
    RTN / "VP_code" / "main_gan.py",
    RTN / "VP_code" / "trainer_gan.py",
    RTN / "VP_code" / "test.py",
    RTN / "VP_code" / "data" / "dataset.py",
    RTN / "VP_code" / "utils" / "data_util.py",
    PAPER / "treatment_identity" / "adapters" / "vp_code.py",
    PAPER / "treatment_identity" / "treatment_identity" / "checks.py",
)


@dataclass(frozen=True)
class RunSpec:
    """One member of the fixed E19 campaign."""

    arm: str
    seed: int
    order_index: int

    @property
    def name(self) -> str:
        return f"e19_{self.arm}_s{self.seed}"

    @property
    def label(self) -> str:
        return f"E19_{self.arm.upper()}_S{self.seed}"

    @property
    def config(self) -> Path:
        return RTN / "configs" / f"{self.name}.yaml"

    @property
    def certificate(self) -> Path:
        return CERTIFICATE_DIR / f"{self.name}.json"

    @property
    def experiment(self) -> Path:
        return RTN / "OUTPUT" / self.name

    @property
    def checkpoint(self) -> Path:
        return self.experiment / "models" / "net_G_20000.pth"

    @property
    def expected_temporal_status(self) -> str:
        return "FAIL" if self.arm == "legacy" else "PASS"


RUNS: tuple[RunSpec, ...] = tuple(
    RunSpec(arm=arm, seed=seed, order_index=index)
    for index, (arm, seed) in enumerate(PLANNED_ORDER)
)


class ValidationErrors(Exception):
    """A collection of fail-closed preflight failures."""

    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        super().__init__("\n".join(self.errors))


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return a streaming SHA-256 without loading checkpoints into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "bytes": stat.st_size,
        "sha256": sha256_file(path),
    }


def canonical_digest(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def manifest_entries_digest(entries: Sequence[Mapping[str, Any]]) -> str:
    """Use exactly the aggregation algorithm in e19_prefix_vs_window.py."""

    digest = hashlib.sha256()
    for entry in entries:
        digest.update(str(entry["path"]).encode())
        digest.update(str(entry["sha256"]).encode())
    return digest.hexdigest()


def current_tree_manifest(root: Path) -> dict[str, Any]:
    """Re-hash every current input file using the launcher's exact algorithm."""

    files = sorted(path for path in root.rglob("*") if path.is_file())
    digest = hashlib.sha256()
    entries = 0
    for path in files:
        relative = path.relative_to(root).as_posix()
        item_hash = sha256_file(path)
        digest.update(relative.encode())
        digest.update(item_hash.encode())
        entries += 1
    return {
        "root": str(root.resolve()),
        "n_files": entries,
        "manifest_sha256": digest.hexdigest(),
    }


def read_json(path: Path, errors: list[str], description: str) -> Any | None:
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        errors.append(f"missing {description}: {path}")
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        errors.append(f"invalid {description} {path}: {exc}")
    return None


def read_yaml(path: Path, errors: list[str]) -> dict[str, Any] | None:
    try:
        value = yaml.safe_load(path.read_text())
    except FileNotFoundError:
        errors.append(f"missing config: {path}")
        return None
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        errors.append(f"invalid YAML {path}: {exc}")
        return None
    if not isinstance(value, dict):
        errors.append(f"config must contain a YAML mapping: {path}")
        return None
    return value


def normalized_training_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Remove only the three deliberately varying identity fields."""

    normalized = copy.deepcopy(dict(config))
    normalized.pop("name", None)
    normalized.pop("seed", None)
    normalized.pop("treatment_env", None)
    return normalized


def train_dataset(config: Mapping[str, Any]) -> Mapping[str, Any] | None:
    datasets = config.get("datasets")
    if not isinstance(datasets, Mapping):
        datasets = config.get("dataset")
    if not isinstance(datasets, Mapping):
        return None
    value = datasets.get("train")
    return value if isinstance(value, Mapping) else None


def validate_frozen_manifest(
    label: str,
    manifest_path: Path,
    expected_root: Path,
    errors: list[str],
) -> dict[str, Any] | None:
    """Validate the frozen JSON internally, without reading the data tree yet."""

    record = read_json(manifest_path, errors, f"{label} manifest")
    if record is None:
        return None
    if not isinstance(record, dict):
        errors.append(f"{label} manifest is not a JSON object: {manifest_path}")
        return None

    root = record.get("root")
    if root is None or Path(str(root)).resolve() != expected_root.resolve():
        errors.append(
            f"{label} manifest root mismatch: got {root!r}, expected {expected_root}"
        )

    entries = record.get("files")
    if not isinstance(entries, list):
        errors.append(f"{label} manifest has no files list: {manifest_path}")
        return None
    expected_count = record.get("n_files")
    if expected_count != len(entries):
        errors.append(
            f"{label} manifest n_files={expected_count!r}, "
            f"but files contains {len(entries)} entries"
        )

    paths: list[str] = []
    structurally_valid = True
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"{label} manifest entry {index} is not an object")
            structurally_valid = False
            continue
        rel = entry.get("path")
        digest = entry.get("sha256")
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute():
            errors.append(f"{label} manifest entry {index} has invalid path {rel!r}")
            structurally_valid = False
        else:
            paths.append(rel)
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            errors.append(
                f"{label} manifest entry {index} has invalid SHA-256 {digest!r}"
            )
            structurally_valid = False
    if paths != sorted(paths):
        errors.append(f"{label} manifest file entries are not in sorted path order")
    if len(paths) != len(set(paths)):
        errors.append(f"{label} manifest contains duplicate paths")

    declared_digest = record.get("manifest_sha256")
    if structurally_valid:
        computed_digest = manifest_entries_digest(entries)
        if declared_digest != computed_digest:
            errors.append(
                f"{label} manifest aggregate hash is internally inconsistent: "
                f"declared {declared_digest}, entries give {computed_digest}"
            )
    return {
        "path": str(manifest_path.resolve()),
        "file_sha256": sha256_file(manifest_path),
        "root": str(expected_root.resolve()),
        "n_files": expected_count,
        "manifest_sha256": declared_digest,
    }


def validate_config(
    spec: RunSpec, errors: list[str]
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    config = read_yaml(spec.config, errors)
    if config is None:
        return None, None

    if config.get("name") != spec.name:
        errors.append(
            f"{spec.name}: YAML name={config.get('name')!r}, expected {spec.name!r}"
        )
    if config.get("seed") != spec.seed:
        errors.append(
            f"{spec.name}: YAML seed={config.get('seed')!r}, expected {spec.seed}"
        )
    if config.get("treatment_env") != ARMS[spec.arm]:
        errors.append(
            f"{spec.name}: YAML treatment_env={config.get('treatment_env')!r}, "
            f"expected {ARMS[spec.arm]!r}"
        )

    dataset = train_dataset(config)
    if dataset is None:
        errors.append(f"{spec.name}: YAML has no datasets.train mapping")
    else:
        expected_dataset = {
            "dataroot_gt": str(DATA_GT),
            "dataroot_lq": str(DATA_LQ),
            "use_precomputed_lq_in_train": True,
            "num_frame": 7,
            "is_train": True,
        }
        for key, expected in expected_dataset.items():
            if dataset.get(key) != expected:
                errors.append(
                    f"{spec.name}: datasets.train.{key}={dataset.get(key)!r}, "
                    f"expected {expected!r}"
                )

    trainer = config.get("trainer")
    max_iters = trainer.get("max_iters") if isinstance(trainer, Mapping) else None
    if max_iters != TARGET_ITERATION:
        errors.append(
            f"{spec.name}: trainer.max_iters={max_iters!r}, "
            f"expected {TARGET_ITERATION}"
        )

    return config, file_record(spec.config)


def validate_certificate(
    spec: RunSpec,
    config_record: Mapping[str, Any] | None,
    frozen_manifests: Mapping[str, Mapping[str, Any] | None],
    errors: list[str],
) -> dict[str, Any] | None:
    certificate = read_json(spec.certificate, errors, f"certificate for {spec.name}")
    if certificate is None:
        return None
    if not isinstance(certificate, dict):
        errors.append(f"{spec.name}: certificate is not a JSON object")
        return None

    expected_scalars = {
        "_arm": spec.arm,
        "_seed": spec.seed,
        "_order_index": spec.order_index,
        "_expected_temporal_window": spec.expected_temporal_status,
    }
    for key, expected in expected_scalars.items():
        if certificate.get(key) != expected:
            errors.append(
                f"{spec.name}: certificate {key}={certificate.get(key)!r}, "
                f"expected {expected!r}"
            )

    precomputed = certificate.get("precomputed_input")
    precomputed_status = (
        precomputed.get("status") if isinstance(precomputed, Mapping) else None
    )
    if precomputed_status != "PASS":
        errors.append(
            f"{spec.name}: certificate precomputed_input status is "
            f"{precomputed_status!r}, expected 'PASS'"
        )
    temporal = certificate.get("temporal_window")
    temporal_status = temporal.get("status") if isinstance(temporal, Mapping) else None
    if temporal_status != spec.expected_temporal_status:
        errors.append(
            f"{spec.name}: certificate temporal_window status is "
            f"{temporal_status!r}, expected {spec.expected_temporal_status!r}"
        )

    config_claim = certificate.get("_config")
    if not isinstance(config_claim, Mapping):
        errors.append(f"{spec.name}: certificate has no _config mapping")
    else:
        claimed_path = config_claim.get("path")
        try:
            path_matches = (
                claimed_path is not None
                and Path(str(claimed_path)).resolve() == spec.config.resolve()
            )
        except (OSError, RuntimeError):
            path_matches = False
        if not path_matches:
            errors.append(
                f"{spec.name}: certificate config path={claimed_path!r}, "
                f"expected {spec.config}"
            )
        actual_config_hash = config_record.get("sha256") if config_record else None
        if config_claim.get("sha256") != actual_config_hash:
            errors.append(
                f"{spec.name}: certificate YAML SHA-256="
                f"{config_claim.get('sha256')!r}, current bytes give "
                f"{actual_config_hash!r}"
            )

    data_claim = certificate.get("_data")
    if not isinstance(data_claim, Mapping):
        errors.append(f"{spec.name}: certificate has no _data mapping")
    else:
        gt = frozen_manifests.get("gt")
        lq = frozen_manifests.get("lq")
        expected_data = {
            "gt": gt.get("manifest_sha256") if gt else None,
            "gt_files": gt.get("n_files") if gt else None,
            "lq": lq.get("manifest_sha256") if lq else None,
            "lq_files": lq.get("n_files") if lq else None,
        }
        for key, expected in expected_data.items():
            if data_claim.get(key) != expected:
                errors.append(
                    f"{spec.name}: certificate _data.{key}="
                    f"{data_claim.get(key)!r}, expected {expected!r}"
                )

    return file_record(spec.certificate)


def find_completion_log(spec: RunSpec) -> Path | None:
    """Return a completed internal training log, never the launcher log."""

    if not spec.experiment.is_dir():
        return None
    candidates = sorted(spec.experiment.glob("train_*.log"))
    for path in reversed(candidates):
        try:
            if COMPLETION_MARKER in path.read_text(errors="replace"):
                return path
        except OSError:
            continue
    return None


def expected_artifact_names() -> tuple[set[str], set[str]]:
    configs = {f"{spec.name}.yaml" for spec in RUNS}
    certificates = {f"{spec.name}.json" for spec in RUNS}
    return configs, certificates


def check_unexpected_campaign_files(errors: list[str]) -> None:
    expected_configs, expected_certificates = expected_artifact_names()
    actual_configs = (
        {path.name for path in (RTN / "configs").glob("e19_*.yaml")}
        if (RTN / "configs").is_dir()
        else set()
    )
    actual_certificates = (
        {path.name for path in CERTIFICATE_DIR.glob("e19_*.json")}
        if CERTIFICATE_DIR.is_dir()
        else set()
    )
    unexpected_configs = sorted(actual_configs - expected_configs)
    unexpected_certificates = sorted(actual_certificates - expected_certificates)
    if unexpected_configs:
        errors.append(f"unexpected E19 configs present: {unexpected_configs}")
    if unexpected_certificates:
        errors.append(
            f"unexpected E19 certificates present: {unexpected_certificates}"
        )


def git_snapshot(repo: Path) -> dict[str, Any]:
    def run_git(*arguments: str) -> tuple[int, str]:
        result = subprocess.run(
            ["git", "-C", str(repo), *arguments],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        return result.returncode, result.stdout.rstrip("\n")

    head_rc, head = run_git("rev-parse", "HEAD")
    status_rc, status = run_git("status", "--porcelain=v1", "--untracked-files=all")
    return {
        "repository": str(repo.resolve()),
        "head": head if head_rc == 0 else None,
        "status_porcelain": status if status_rc == 0 else None,
        "head_command_rc": head_rc,
        "status_command_rc": status_rc,
        "clean": status_rc == 0 and status == "",
    }


def evaluation_command(out_dir: Path) -> list[str]:
    command = [
        str(PYTHON),
        str(FAIR_EVALUATOR),
        "--iter",
        str(TARGET_ITERATION),
        "--out",
        str(out_dir.resolve()),
        "--only",
        "E19_",
        "--no-noref",
        "--extra-cells",
    ]
    command.extend(
        f"rtn:{spec.label}:{spec.experiment.resolve()}" for spec in RUNS
    )
    return command


def printable_evaluation_command(out_dir: Path) -> str:
    env = "RTN_FRAME_INDEX=correct_window RTN_PRECOMPUTED_LQ=0"
    return env + " " + shlex.join(evaluation_command(out_dir))


def validate_campaign(deep: bool = True) -> dict[str, Any]:
    """Validate the whole campaign or raise one aggregated exception.

    The first pass is intentionally cheap.  If a run is missing, no checkpoint
    or 48,000-file data tree is hashed.  This makes ``--check`` safe and useful
    while the sequential campaign is still running.
    """

    errors: list[str] = []
    check_unexpected_campaign_files(errors)

    frozen: dict[str, dict[str, Any] | None] = {
        "gt": validate_frozen_manifest(
            "GT", MANIFEST_DIR / "gt.json", DATA_GT, errors
        ),
        "lq": validate_frozen_manifest(
            "LQ", MANIFEST_DIR / "lq.json", DATA_LQ, errors
        ),
    }

    run_data: list[dict[str, Any]] = []
    normalized_configs: dict[str, str] = {}
    completed_logs: dict[str, Path] = {}
    for spec in RUNS:
        before = len(errors)
        config, config_record = validate_config(spec, errors)
        if config is not None:
            normalized_configs[spec.name] = canonical_digest(
                normalized_training_config(config)
            )
        certificate_record = validate_certificate(
            spec, config_record, frozen, errors
        )

        checkpoint_present = spec.checkpoint.is_file()
        if not checkpoint_present:
            errors.append(f"missing checkpoint: {spec.checkpoint}")
        elif spec.checkpoint.stat().st_size <= 0:
            errors.append(f"empty checkpoint: {spec.checkpoint}")

        completion_log = find_completion_log(spec) if checkpoint_present else None
        if checkpoint_present and completion_log is None:
            errors.append(
                f"{spec.name}: checkpoint exists but no train_*.log contains "
                f"the exact 20,000-iteration completion marker"
            )
        elif completion_log is not None:
            completed_logs[spec.name] = completion_log

        run_data.append(
            {
                "name": spec.name,
                "label": spec.label,
                "arm": spec.arm,
                "seed": spec.seed,
                "order_index": spec.order_index,
                "expected_treatment_env": ARMS[spec.arm],
                "config": config_record,
                "certificate": certificate_record,
                "checkpoint_path": str(spec.checkpoint.resolve()),
                "completion_log_path": (
                    str(completion_log.resolve()) if completion_log else None
                ),
                "shallow_valid": len(errors) == before,
            }
        )

    if normalized_configs:
        reference_name = RUNS[0].name
        reference = normalized_configs.get(reference_name)
        for name, digest in normalized_configs.items():
            if reference is not None and digest != reference:
                errors.append(
                    f"{name}: training YAML differs from {reference_name} beyond "
                    "the allowed name/seed/treatment_env fields"
                )

    # Do not hash large artifacts until every cheap identity/completion check is
    # clean.  This also avoids reading a checkpoint that might still be written.
    if errors or not deep:
        if errors:
            raise ValidationErrors(errors)
        return {
            "schema": "e19-preflight-v1",
            "generated_at": now_iso(),
            "deep_hashes": False,
            "planned_order": [
                {
                    "order_index": spec.order_index,
                    "arm": spec.arm,
                    "seed": spec.seed,
                    "name": spec.name,
                }
                for spec in RUNS
            ],
            "runs": run_data,
        }

    for key, root in (("gt", DATA_GT), ("lq", DATA_LQ)):
        current = current_tree_manifest(root)
        expected = frozen[key]
        if expected is None:  # guarded above; retained for type narrowing
            continue
        if current["n_files"] != expected["n_files"]:
            errors.append(
                f"{key.upper()} tree file count changed: frozen "
                f"{expected['n_files']}, current {current['n_files']}"
            )
        if current["manifest_sha256"] != expected["manifest_sha256"]:
            errors.append(
                f"{key.upper()} tree bytes changed: frozen "
                f"{expected['manifest_sha256']}, current "
                f"{current['manifest_sha256']}"
            )
        expected["current_tree"] = current

    code_records: list[dict[str, Any]] = []
    for path in CODE_PATHS:
        if not path.is_file():
            errors.append(f"missing provenance code file: {path}")
        else:
            code_records.append(file_record(path))

    frozen_inputs: dict[str, str] = {}
    for item in frozen.values():
        if item is not None:
            frozen_inputs[item["path"]] = item["file_sha256"]
    for item in code_records:
        frozen_inputs[item["path"]] = item["sha256"]

    for item, spec in zip(run_data, RUNS):
        # Config/certificate records were already hashed in the cheap pass.
        for field in ("config", "certificate"):
            record = item[field]
            if record:
                frozen_inputs[record["path"]] = record["sha256"]
        checkpoint_record = file_record(spec.checkpoint)
        log_record = file_record(completed_logs[spec.name])
        item["checkpoint"] = checkpoint_record
        item["completion_log"] = log_record
        frozen_inputs[checkpoint_record["path"]] = checkpoint_record["sha256"]
        frozen_inputs[log_record["path"]] = log_record["sha256"]

    if errors:
        raise ValidationErrors(errors)

    return {
        "schema": "e19-preflight-v1",
        "generated_at": now_iso(),
        "deep_hashes": True,
        "claim_scope": (
            "3 paired seeds; full-reference fair_testset; descriptive deltas only"
        ),
        "planned_order": [
            {
                "order_index": spec.order_index,
                "arm": spec.arm,
                "seed": spec.seed,
                "name": spec.name,
                "label": spec.label,
            }
            for spec in RUNS
        ],
        "frozen_manifests": frozen,
        "runs": run_data,
        "code": code_records,
        "git": git_snapshot(RTN),
        "known_provenance_limitations": [
            (
                "The on-disk training launcher and certificate package were "
                "hardened after the long-lived E19 launcher process started. "
                "Their closeout hashes identify the current files, not "
                "byte-level proof of the Python source already loaded for "
                "completed arms. The RTN loader/trainer was not edited during "
                "the campaign. A fully byte-frozen replication would require "
                "rerunning all six arms under the hardened launcher."
            ),
            (
                "GPU exclusivity was checked at campaign launch and must be "
                "assessed from retained logs; no historical GPU-process monitor "
                "was recorded for every completed arm."
            ),
        ],
        "evaluation": {
            "program": str(FAIR_EVALUATOR),
            "environment_overrides": {
                "RTN_FRAME_INDEX": "correct_window",
                "RTN_PRECOMPUTED_LQ": "0",
            },
            "command_template": printable_evaluation_command(DEFAULT_OUT),
            "full_reference_metrics": list(METRICS),
            "no_reference_metrics": False,
            "expected_clips_per_cell": EXPECTED_CLIPS,
        },
        "frozen_inputs": dict(sorted(frozen_inputs.items())),
        "frozen_inputs_digest": canonical_digest(
            dict(sorted(frozen_inputs.items()))
        ),
    }


def gpu_compute_processes() -> list[str]:
    """Fail closed when GPU occupancy cannot be established."""

    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValidationErrors([f"cannot establish GPU occupancy: {exc}"]) from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise ValidationErrors(
            [f"nvidia-smi failed while checking GPU occupancy: {detail}"]
        )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def load_per_cell_metrics(
    directory: Path,
) -> tuple[dict[tuple[str, int], dict[str, float]], dict[tuple[str, int], set[str]]]:
    """Validate and average the evaluator's clip-level files."""

    errors: list[str] = []
    means: dict[tuple[str, int], dict[str, float]] = {}
    clips: dict[tuple[str, int], set[str]] = {}
    for spec in RUNS:
        path = directory / f"per_cell_rtn__{spec.label}.csv"
        if not path.is_file():
            errors.append(f"missing per-cell metrics: {path}")
            continue
        try:
            with path.open(newline="") as handle:
                reader = csv.DictReader(handle)
                if reader.fieldnames is None or not set(("clip", *METRICS)).issubset(
                    reader.fieldnames
                ):
                    errors.append(
                        f"{path}: expected columns clip,{','.join(METRICS)}; "
                        f"got {reader.fieldnames}"
                    )
                    continue
                rows = list(reader)
        except (OSError, csv.Error) as exc:
            errors.append(f"cannot read {path}: {exc}")
            continue

        if len(rows) != EXPECTED_CLIPS:
            errors.append(
                f"{path}: contains {len(rows)} clips, expected exactly "
                f"{EXPECTED_CLIPS}"
            )
        clip_names = [row.get("clip", "") for row in rows]
        if any(not name for name in clip_names):
            errors.append(f"{path}: contains an empty clip identifier")
        if len(clip_names) != len(set(clip_names)):
            errors.append(f"{path}: contains duplicate clip identifiers")
        clips[(spec.arm, spec.seed)] = set(clip_names)

        values: dict[str, list[float]] = {metric: [] for metric in METRICS}
        for row_index, row in enumerate(rows, start=2):
            for metric in METRICS:
                try:
                    value = float(row[metric])
                except (KeyError, TypeError, ValueError):
                    errors.append(
                        f"{path}:{row_index}: invalid {metric}={row.get(metric)!r}"
                    )
                    continue
                if not math.isfinite(value):
                    errors.append(
                        f"{path}:{row_index}: non-finite {metric}={value!r}"
                    )
                    continue
                values[metric].append(value)
        if all(len(values[metric]) == len(rows) for metric in METRICS) and rows:
            means[(spec.arm, spec.seed)] = {
                metric: statistics.fmean(values[metric]) for metric in METRICS
            }

    clip_sets = list(clips.items())
    if clip_sets:
        reference_key, reference_clips = clip_sets[0]
        for key, current_clips in clip_sets[1:]:
            if current_clips != reference_clips:
                errors.append(
                    f"clip-set mismatch: {key} differs from {reference_key}"
                )

    validate_comparison_csv(directory, errors)
    if errors:
        raise ValidationErrors(errors)
    return means, clips


def validate_comparison_csv(directory: Path, errors: list[str]) -> None:
    path = directory / "comparison_crossarch.csv"
    if not path.is_file():
        errors.append(f"missing evaluator summary: {path}")
        return
    try:
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, csv.Error) as exc:
        errors.append(f"cannot read evaluator summary {path}: {exc}")
        return
    expected_labels = {spec.label for spec in RUNS}
    actual_labels = {
        row.get("dataset")
        for row in rows
        if row.get("arch") == "rtn" and row.get("dataset")
    }
    if actual_labels != expected_labels or len(rows) != len(RUNS):
        errors.append(
            f"{path}: expected exactly six RTN E19 rows {sorted(expected_labels)}, "
            f"got {len(rows)} rows and labels {sorted(actual_labels)}"
        )
    for row in rows:
        try:
            clips = int(row.get("n_clips", ""))
        except (TypeError, ValueError):
            errors.append(f"{path}: invalid n_clips in row {row!r}")
            continue
        if clips != EXPECTED_CLIPS:
            errors.append(
                f"{path}: {row.get('dataset')} has n_clips={clips}, "
                f"expected {EXPECTED_CLIPS}"
            )


def build_descriptive_tables(
    means: Mapping[tuple[str, int], Mapping[str, float]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Pure transformation from six cell means to paired/descriptive tables."""

    expected_keys = {(arm, seed) for arm in ARMS for seed in SEEDS}
    missing = expected_keys - set(means)
    unexpected = set(means) - expected_keys
    if missing or unexpected:
        raise ValueError(
            f"cell means mismatch; missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}"
        )

    cell_rows: list[dict[str, Any]] = []
    for spec in RUNS:
        for metric in METRICS:
            cell_rows.append(
                {
                    "arm": spec.arm,
                    "seed": spec.seed,
                    "order_index": spec.order_index,
                    "label": spec.label,
                    "metric": metric,
                    "mean_over_clips": float(means[(spec.arm, spec.seed)][metric]),
                    "n_clips": EXPECTED_CLIPS,
                }
            )

    paired_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        for metric in METRICS:
            legacy = float(means[("legacy", seed)][metric])
            window = float(means[("window", seed)][metric])
            raw_delta = window - legacy
            oriented_delta = (
                raw_delta if HIGHER_IS_BETTER[metric] else -raw_delta
            )
            if oriented_delta > 0:
                direction = "window_better"
            elif oriented_delta < 0:
                direction = "legacy_better"
            else:
                direction = "tie"
            paired_rows.append(
                {
                    "seed": seed,
                    "metric": metric,
                    "better_direction": (
                        "higher" if HIGHER_IS_BETTER[metric] else "lower"
                    ),
                    "legacy_mean": legacy,
                    "window_mean": window,
                    "delta_window_minus_legacy": raw_delta,
                    "improvement_oriented_delta": oriented_delta,
                    "descriptive_direction": direction,
                }
            )

    summary_rows: list[dict[str, Any]] = []
    for metric in METRICS:
        metric_rows = [row for row in paired_rows if row["metric"] == metric]
        raw = [float(row["delta_window_minus_legacy"]) for row in metric_rows]
        oriented = [
            float(row["improvement_oriented_delta"]) for row in metric_rows
        ]
        summary_rows.append(
            {
                "metric": metric,
                "better_direction": (
                    "higher" if HIGHER_IS_BETTER[metric] else "lower"
                ),
                "n_paired_seeds": len(raw),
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
    return cell_rows, paired_rows, summary_rows


def format_csv_value(value: Any) -> Any:
    if isinstance(value, float):
        return f"{value:.12g}"
    return value


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write an empty CSV: {path}")
    fieldnames = list(rows[0].keys())
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {key: format_csv_value(row.get(key)) for key in fieldnames}
            )
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_sha256sums(directory: Path) -> int:
    """Hash every result/provenance file; SHA256SUMS excludes only itself."""

    manifest = directory / "SHA256SUMS"
    files = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path != manifest
    )
    temporary = directory / "SHA256SUMS.tmp"
    with temporary.open("w") as handle:
        for path in files:
            relative = path.relative_to(directory).as_posix()
            handle.write(f"{sha256_file(path)}  {relative}\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, manifest)
    return len(files)


def run_evaluation(final_out: Path) -> int:
    try:
        preflight = validate_campaign(deep=True)
        processes = gpu_compute_processes()
    except ValidationErrors as exc:
        print_validation_failure(exc.errors)
        return 2
    if processes:
        print("[REFUSED] GPU has active compute processes; E19 evaluation not started.")
        for process in processes:
            print(f"  - {process}")
        return 3

    final_out = final_out.resolve()
    if final_out.exists():
        print(
            f"[REFUSED] output already exists and will not be overwritten: {final_out}"
        )
        return 4
    final_out.parent.mkdir(parents=True, exist_ok=True)
    staging = final_out.parent / f".{final_out.name}.staging-{os.getpid()}"
    if staging.exists():
        print(f"[REFUSED] staging path already exists: {staging}")
        return 4
    staging.mkdir(parents=False)

    command = evaluation_command(staging)
    preflight["evaluation"]["actual_command"] = shlex.join(command)
    preflight["evaluation"]["staging_output"] = str(staging)
    write_json(staging / "e19_preflight_provenance.json", preflight)

    environment = os.environ.copy()
    # Evaluation itself uses one fixed loader path for all six checkpoints.  The
    # treatment happened during training; evaluation must not reintroduce it.
    environment.update(
        {"RTN_FRAME_INDEX": "correct_window", "RTN_PRECOMPUTED_LQ": "0"}
    )
    driver_log = staging / "e19_eval_driver.log"
    print("[RUN] campaign validated; invoking the E18 fair evaluator once:")
    print("  " + printable_evaluation_command(staging))
    with driver_log.open("w") as handle:
        handle.write("command: " + shlex.join(command) + "\n")
        handle.write(
            "environment overrides: RTN_FRAME_INDEX=correct_window "
            "RTN_PRECOMPUTED_LQ=0\n\n"
        )
        handle.flush()
        result = subprocess.run(
            command,
            cwd=str(ROOT),
            env=environment,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if result.returncode != 0:
        print(
            f"[FAILED] fair evaluator rc={result.returncode}; partial evidence kept "
            f"only in staging: {staging}"
        )
        return 5

    try:
        means, clip_sets = load_per_cell_metrics(staging)
        cell_rows, paired_rows, summary_rows = build_descriptive_tables(means)
        postflight = validate_campaign(deep=True)
    except (ValidationErrors, ValueError) as exc:
        errors = exc.errors if isinstance(exc, ValidationErrors) else [str(exc)]
        print_validation_failure(errors, prefix="[FAILED AFTER EVALUATION]")
        print(f"Partial evidence kept only in staging: {staging}")
        return 6

    if (
        postflight["frozen_inputs_digest"]
        != preflight["frozen_inputs_digest"]
        or postflight["frozen_inputs"] != preflight["frozen_inputs"]
    ):
        print(
            "[FAILED AFTER EVALUATION] campaign inputs/code changed during "
            "evaluation; result directory will not be published."
        )
        print(f"Partial evidence kept only in staging: {staging}")
        return 7

    write_csv(staging / "e19_cell_means.csv", cell_rows)
    write_csv(staging / "e19_paired_deltas_by_seed.csv", paired_rows)
    write_csv(staging / "e19_descriptive_summary.csv", summary_rows)

    provenance = {
        "schema": "e19-evaluation-v1",
        "generated_at": now_iso(),
        "preflight": preflight,
        "postflight_frozen_inputs_digest": postflight["frozen_inputs_digest"],
        "input_hashes_unchanged_after_evaluation": True,
        "metric_files": {
            spec.name: {
                "label": spec.label,
                "path": f"per_cell_rtn__{spec.label}.csv",
                "n_clips": len(clip_sets[(spec.arm, spec.seed)]),
            }
            for spec in RUNS
        },
        "derived_outputs": {
            "cell_means": "e19_cell_means.csv",
            "paired_seed_deltas": "e19_paired_deltas_by_seed.csv",
            "descriptive_summary": "e19_descriptive_summary.csv",
        },
        "statistical_scope": {
            "unit": "seed",
            "paired_seeds": list(SEEDS),
            "delta_definition": "window_minus_legacy",
            "primary_metric": "LPIPS",
            "inferential_tests": None,
            "confidence_intervals": None,
            "equivalence_claim": None,
            "note": (
                "Three paired seeds are summarized descriptively; no p-values "
                "or equivalence/non-inferiority conclusion is produced."
            ),
        },
        "hash_manifest": "SHA256SUMS (the manifest excludes only itself)",
    }
    write_json(staging / "e19_evaluation_provenance.json", provenance)
    artifact_count = write_sha256sums(staging)
    staging.rename(final_out)
    print(f"[OK] E19 evaluation published atomically: {final_out}")
    print(f"[OK] {artifact_count} files frozen in {final_out / 'SHA256SUMS'}")
    print(
        "[SCOPE] Descriptive paired-seed deltas only; no p-values or "
        "equivalence claim."
    )
    return 0


def print_validation_failure(
    errors: Sequence[str], prefix: str = "[NOT READY]"
) -> None:
    print(f"{prefix} E19 campaign failed {len(errors)} preflight check(s):")
    for error in errors:
        print(f"  - {error}")
    print("No inference was run and no campaign artifact was modified.")


def run_self_tests() -> int:
    """Small tests for the pure ordering/normalization/statistics logic."""

    assert [(run.arm, run.seed, run.order_index) for run in RUNS] == [
        ("legacy", 2021, 0),
        ("window", 2021, 1),
        ("window", 7, 2),
        ("legacy", 7, 3),
        ("legacy", 424242, 4),
        ("window", 424242, 5),
    ]

    baseline = {
        "name": "e19_legacy_s2021",
        "seed": 2021,
        "treatment_env": ARMS["legacy"],
        "datasets": {"train": {"num_frame": 7}},
        "trainer": {"max_iters": 20_000},
    }
    variant = copy.deepcopy(baseline)
    variant.update(
        {
            "name": "e19_window_s7",
            "seed": 7,
            "treatment_env": ARMS["window"],
        }
    )
    assert normalized_training_config(baseline) == normalized_training_config(
        variant
    )

    synthetic: dict[tuple[str, int], dict[str, float]] = {}
    for seed_index, seed in enumerate(SEEDS, start=1):
        synthetic[("legacy", seed)] = {
            "PSNR": 20.0,
            "SSIM": 0.70,
            "LPIPS": 0.30,
            "DISTS": 0.20,
        }
        synthetic[("window", seed)] = {
            "PSNR": 20.0 + seed_index,
            "SSIM": 0.70 + 0.01 * seed_index,
            "LPIPS": 0.30 - 0.01 * seed_index,
            "DISTS": 0.20 - 0.02 * seed_index,
        }
    cells, pairs, summary = build_descriptive_tables(synthetic)
    assert len(cells) == 6 * 4
    assert len(pairs) == 3 * 4
    assert len(summary) == 4
    lpips_pairs = [row for row in pairs if row["metric"] == "LPIPS"]
    assert all(row["descriptive_direction"] == "window_better" for row in lpips_pairs)
    lpips_summary = next(row for row in summary if row["metric"] == "LPIPS")
    assert math.isclose(
        lpips_summary["mean_delta_window_minus_legacy"], -0.02, abs_tol=1e-12
    )
    assert lpips_summary["window_better_seeds"] == 3
    assert all(
        forbidden not in set().union(*(row.keys() for row in summary))
        for forbidden in ("p_value", "equivalence", "confidence_interval")
    )

    example_entries = [
        {"path": "a.png", "sha256": "0" * 64},
        {"path": "b.png", "sha256": "1" * 64},
    ]
    manual = hashlib.sha256()
    for entry in example_entries:
        manual.update(entry["path"].encode())
        manual.update(entry["sha256"].encode())
    assert manifest_entries_digest(example_entries) == manual.hexdigest()

    print("[OK] E19 evaluator pure-function tests passed.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--check",
        action="store_true",
        help="read-only, fail-closed validation; never runs inference",
    )
    modes.add_argument(
        "--print-command",
        action="store_true",
        help="print the exact future eval_fair_cross_arch.py invocation",
    )
    modes.add_argument(
        "--evaluate",
        action="store_true",
        help="validate, evaluate all six cells, derive paired summaries",
    )
    modes.add_argument(
        "--self-test",
        action="store_true",
        help="run pure-function tests only",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"new atomic result directory (default: {DEFAULT_OUT})",
    )
    arguments = parser.parse_args(argv)

    if arguments.self_test:
        return run_self_tests()
    if arguments.print_command:
        print(printable_evaluation_command(arguments.out))
        return 0
    if arguments.check:
        try:
            snapshot = validate_campaign(deep=True)
        except ValidationErrors as exc:
            print_validation_failure(exc.errors)
            return 2
        print("[READY] all six E19 runs and frozen inputs passed preflight.")
        print(f"Frozen-input digest: {snapshot['frozen_inputs_digest']}")
        print("Future invocation:")
        print("  " + printable_evaluation_command(arguments.out))
        print("No inference was run and no campaign artifact was modified.")
        return 0
    if arguments.evaluate:
        return run_evaluation(arguments.out)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
