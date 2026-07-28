#!/usr/bin/env python3
"""Independent, read-only, fail-closed validator for the final E19 result.

The production validator reads only the atomically published result, its
declared immutable inputs, and the fixed ``dataset/fair_testset``.  It never
looks for, enumerates, or reads an E19 staging directory.  It does not launch
CUDA work and it does not recompute perceptual metrics.  Both the preliminary
``e19-evaluation-v1`` layout and the fail-closed
``e19-strict-fullref-evaluation-v1`` layout are supported; the provenance
schema is detected automatically unless ``--schema`` pins one explicitly.

The fair-testset tree digest used here is deliberately explicit.  For every
regular file, sorted by its POSIX path relative to the selected GT or LQ root,
append

    UTF8(relative_path) || ASCII(SHA256(file_bytes).hexdigest())

to one SHA-256 state.  There is no separator or newline between the two byte
strings or between records.  The final state hexadecimal digest is the tree
hash.  The frozen expected values are:

* GT: ``65ba85a49cf6845bbc0e54a04e836a8968b15e963c5da36cd9ec2993d4560589``
* LQ: ``087043f7452bf80e76b08eff0d0c6644361cec7654c67a95b8fdfc415f86ecf1``

The only optional write is ``--write-sidecar PATH``.  It is refused unless the
target is outside the result directory, and it is published with an atomic
``os.replace`` in the sidecar's own directory.

This program validates structure, bytes, provenance, and arithmetic.  It does
not interpret, rank, or attach inferential meaning to metric values.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import stat
import statistics
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from PIL import Image, UnidentifiedImageError


PROJECT = Path("/home/laura/02ImproveData")
PAPER = PROJECT / "paper"
DEFAULT_RESULT = (
    PROJECT / "metricas" / "fair_eval" / "e19_prefix_vs_window_strict_v1"
)
FAIR_ROOT = PROJECT / "dataset" / "fair_testset"
FAIR_GT = FAIR_ROOT / "GT"
FAIR_LQ = FAIR_ROOT / "LQ"
FAIR_MANIFEST = PAPER / "data" / "e19_fair_testset_v1.json"
FAIR_EVALUATOR = PROJECT / "herramientas" / "eval_fair_cross_arch.py"
EVALUATION_PYTHON = Path("/home/laura/miniconda3/envs/rrtn/bin/python")
RTN_OUTPUT = PROJECT / "zBringing-Old-Films-Back-to-Life" / "OUTPUT"

SCHEMA_AUTO = "auto"
SCHEMA_PRELIMINARY = "preliminary_v1"
SCHEMA_STRICT = "strict_fullref_v1"
SCHEMA_CHOICES = (SCHEMA_AUTO, SCHEMA_PRELIMINARY, SCHEMA_STRICT)
PROVENANCE_SCHEMAS = {
    "e19-evaluation-v1": SCHEMA_PRELIMINARY,
    "e19-strict-fullref-evaluation-v1": SCHEMA_STRICT,
}
PREFLIGHT_SCHEMAS = {
    SCHEMA_PRELIMINARY: "e19-preflight-v1",
    SCHEMA_STRICT: "e19-strict-fullref-preflight-v1",
}

SEEDS = (2021, 7, 424242)
METRICS = ("PSNR", "SSIM", "LPIPS", "DISTS")
HIGHER_IS_BETTER = {
    "PSNR": True,
    "SSIM": True,
    "LPIPS": False,
    "DISTS": False,
}
PLANNED_ORDER = (
    ("legacy", 2021),
    ("window", 2021),
    ("window", 7),
    ("legacy", 7),
    ("legacy", 424242),
    ("window", 424242),
)
ORDER_INDEX = {key: index for index, key in enumerate(PLANNED_ORDER)}

EXPECTED_CLIPS = tuple(f"{index:03d}" for index in range(20))
EXPECTED_FRAME_NAMES = {
    clip: tuple(f"{index:08d}.png" for index in range(100 if int(clip) < 12 else 60))
    for clip in EXPECTED_CLIPS
}
EXPECTED_FRAMES = sum(len(value) for value in EXPECTED_FRAME_NAMES.values())
EXPECTED_GT_TREE_HASH = (
    "65ba85a49cf6845bbc0e54a04e836a8968b15e963c5da36cd9ec2993d4560589"
)
EXPECTED_LQ_TREE_HASH = (
    "087043f7452bf80e76b08eff0d0c6644361cec7654c67a95b8fdfc415f86ecf1"
)
INPUT_SIZE = (320, 180)
OUTPUT_SIZE = (640, 368)
VIDEO_SIZE = (640, 736)
EXPECTED_FPS = 15.0
EXPECTED_ITERATION = 20_000

MANIFEST_FILE = "SHA256SUMS"
PREFLIGHT_FILE = "e19_preflight_provenance.json"
PROVENANCE_FILE = "e19_evaluation_provenance.json"
INTERNAL_DRIVER_FILE = "e19_eval_driver.log"
COMPARISON_FILE = "comparison_crossarch.csv"
COMPARISON_MD = "comparison_crossarch.md"
CELL_FILE = "e19_cell_means.csv"
PAIRED_FILE = "e19_paired_deltas_by_seed.csv"
SUMMARY_FILE = "e19_descriptive_summary.csv"
STRICT_CROSSARCH_FILE = "strict_crossarch_provenance.json"

PER_CELL_FIELDS = ("clip", *METRICS)
PER_FRAME_FIELDS = (
    "clip",
    "frame",
    "output_relpath",
    "gt_relpath",
    "width",
    "height",
    *METRICS,
)
COMPARISON_FIELDS = (
    "arch",
    "dataset",
    *METRICS,
    "n_clips",
    "n_frames",
)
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
COMPARISON_ABS_TOL = 5.0001e-5
ERROR_PATTERNS = (
    re.compile(r"\btraceback\b", re.IGNORECASE),
    re.compile(r"\bruntimeerror\b", re.IGNORECASE),
    re.compile(r"\b(?:cuda\s+)?out of memory\b", re.IGNORECASE),
    re.compile(r"\bcuda error\b", re.IGNORECASE),
    re.compile(r"\bfilenotfounderror\b", re.IGNORECASE),
    re.compile(r"\bassertionerror\b", re.IGNORECASE),
    re.compile(r"\bsegmentation fault\b", re.IGNORECASE),
    re.compile(r"\bexception\b", re.IGNORECASE),
    re.compile(r"\bkilled\b", re.IGNORECASE),
    re.compile(r"(?:^|\s)\[(?:failed|x|!)\]", re.IGNORECASE | re.MULTILINE),
)


class StrictValidationError(ValueError):
    """A final E19 artifact violates the strict frozen contract."""


@dataclass(frozen=True)
class Run:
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
    def metric_file(self) -> str:
        return f"per_cell_rtn__{self.label}.csv"

    @property
    def infer_log(self) -> str:
        return f"infer_rtn__{self.label}.log"

    @property
    def per_frame_file(self) -> str:
        return f"per_frame_rtn__{self.label}.csv"

    @property
    def runtime_file(self) -> str:
        return f"runtime_rtn__{self.label}.json"


RUNS = tuple(
    Run(arm=arm, seed=seed, order_index=index)
    for index, (arm, seed) in enumerate(PLANNED_ORDER)
)


@dataclass(frozen=True)
class InventoryExpectation:
    """Parameterized image-tree contract, also used by the synthetic self-test."""

    frame_names: Mapping[str, tuple[str, ...]]
    image_size: tuple[int, int]
    image_mode: str = "RGB"
    expected_tree_hash: str | None = None
    require_png: bool = True

    @property
    def clips(self) -> tuple[str, ...]:
        return tuple(self.frame_names)

    @property
    def n_frames(self) -> int:
        return sum(len(names) for names in self.frame_names.values())


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_digest(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def tree_digest(
    root: Path, relative_files: Sequence[PurePosixPath] | None = None
) -> tuple[int, str]:
    """Return the explicitly documented path-plus-file-SHA-256 tree digest."""

    if relative_files is None:
        relative_files = tuple(
            PurePosixPath(path.relative_to(root).as_posix())
            for path in sorted(root.rglob("*"))
            if path.is_file()
        )
    ordered = sorted(relative_files, key=lambda item: item.as_posix())
    digest = hashlib.sha256()
    for relative in ordered:
        path = root.joinpath(*relative.parts)
        digest.update(relative.as_posix().encode("utf-8"))
        digest.update(sha256_file(path).encode("ascii"))
    return len(ordered), digest.hexdigest()


def absolute_without_resolving(path: Path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def require_plain_directory(path: Path, context: str) -> None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError as exc:
        raise StrictValidationError(f"missing {context}: {path}") from exc
    if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
        raise StrictValidationError(
            f"{context} must be a real, non-symlink directory: {path}"
        )


def require_plain_file(path: Path, context: str, *, nonempty: bool = True) -> None:
    try:
        record = path.lstat()
    except FileNotFoundError as exc:
        raise StrictValidationError(f"missing {context}: {path}") from exc
    if stat.S_ISLNK(record.st_mode) or not stat.S_ISREG(record.st_mode):
        raise StrictValidationError(
            f"{context} must be a regular, non-symlink file: {path}"
        )
    if nonempty and record.st_size <= 0:
        raise StrictValidationError(f"empty {context}: {path}")


def reject_staging_path(path: Path) -> None:
    suspicious = [part for part in path.parts if "staging" in part.casefold()]
    if suspicious:
        raise StrictValidationError(
            f"refusing a staging-like result path ({suspicious}): {path}"
        )


def scan_plain_files(root: Path) -> set[str]:
    """List all files while rejecting symlinks and special filesystem nodes."""

    files: set[str] = set()
    for current_text, directories, names in os.walk(root, followlinks=False):
        current = Path(current_text)
        for name in directories:
            child = current / name
            mode = child.lstat().st_mode
            if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
                raise StrictValidationError(
                    f"non-plain directory inside result: {child}"
                )
        for name in names:
            child = current / name
            mode = child.lstat().st_mode
            if stat.S_ISLNK(mode) or not stat.S_ISREG(mode):
                raise StrictValidationError(f"non-regular file inside result: {child}")
            files.add(child.relative_to(root).as_posix())
    return files


def validate_sha256sums(result: Path) -> dict[str, str]:
    """Validate syntax, ordering, exhaustiveness, and every listed byte hash."""

    manifest = result / MANIFEST_FILE
    require_plain_file(manifest, MANIFEST_FILE)
    entries: dict[str, str] = {}
    ordered_paths: list[str] = []
    try:
        lines = manifest.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise StrictValidationError(f"cannot read {manifest}: {exc}") from exc
    if not lines:
        raise StrictValidationError(f"empty checksum manifest: {manifest}")
    for number, line in enumerate(lines, start=1):
        if not line:
            raise StrictValidationError(f"{manifest}:{number}: empty line")
        try:
            expected, relative_text = line.split("  ", 1)
        except ValueError as exc:
            raise StrictValidationError(
                f"{manifest}:{number}: expected '<sha256>  <relative path>'"
            ) from exc
        relative = PurePosixPath(relative_text)
        if not SHA256_RE.fullmatch(expected):
            raise StrictValidationError(
                f"{manifest}:{number}: invalid SHA-256 {expected!r}"
            )
        if (
            relative.is_absolute()
            or relative_text != relative.as_posix()
            or relative_text == MANIFEST_FILE
            or any(part in ("", ".", "..") for part in relative.parts)
        ):
            raise StrictValidationError(
                f"{manifest}:{number}: unsafe path {relative_text!r}"
            )
        if relative_text in entries:
            raise StrictValidationError(
                f"{manifest}:{number}: duplicate path {relative_text!r}"
            )
        entries[relative_text] = expected
        ordered_paths.append(relative_text)
    # The producer sorts ``Path`` objects, whose deterministic ordering compares
    # path components (so ``clip/frame.png`` precedes the sibling ``clip.avi``).
    # That is not identical to sorting the rendered POSIX strings.
    producer_order = [
        item.as_posix()
        for item in sorted(PurePosixPath(value) for value in ordered_paths)
    ]
    if ordered_paths != producer_order:
        raise StrictValidationError(
            f"{manifest}: paths are not in the producer's canonical Path order"
        )

    actual = scan_plain_files(result)
    actual.discard(MANIFEST_FILE)
    if actual != set(entries):
        raise StrictValidationError(
            f"{manifest} is not exhaustive: "
            f"listed-but-missing={sorted(set(entries) - actual)}, "
            f"present-but-unlisted={sorted(actual - set(entries))}"
        )
    for relative_text, expected in entries.items():
        path = result.joinpath(*PurePosixPath(relative_text).parts)
        observed = sha256_file(path)
        if observed != expected:
            raise StrictValidationError(
                f"checksum mismatch for {relative_text}: "
                f"expected {expected}, observed {observed}"
            )
    return entries


def reject_duplicate_json_keys(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    """Build one JSON object while refusing duplicate member names."""

    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise StrictValidationError(f"duplicate JSON member {key!r}")
        value[key] = item
    return value


def load_json(path: Path, context: str) -> Any:
    require_plain_file(path, context)
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_json_keys,
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise StrictValidationError(f"invalid {context} {path}: {exc}") from exc


def detect_result_schema(result: Path, requested: str = SCHEMA_AUTO) -> str:
    """Return the frozen layout contract, optionally checking an explicit pin."""

    provenance = load_json(result / PROVENANCE_FILE, PROVENANCE_FILE)
    if not isinstance(provenance, Mapping):
        raise StrictValidationError(f"{PROVENANCE_FILE}: expected a JSON object")
    provenance_schema = provenance.get("schema")
    detected = PROVENANCE_SCHEMAS.get(str(provenance_schema))
    if detected is None:
        raise StrictValidationError(
            f"{PROVENANCE_FILE}: unsupported schema {provenance_schema!r}"
        )
    if requested != SCHEMA_AUTO and requested != detected:
        raise StrictValidationError(
            f"--schema={requested} conflicts with provenance schema "
            f"{provenance_schema!r} ({detected})"
        )
    return detected


def parse_iso_datetime(value: Any, context: str) -> datetime:
    if not isinstance(value, str):
        raise StrictValidationError(f"{context}: expected ISO datetime string")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise StrictValidationError(
            f"{context}: invalid ISO datetime {value!r}"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise StrictValidationError(f"{context}: timezone offset is required")
    return parsed


def parse_int(value: Any, context: str) -> int:
    text = str(value).strip()
    try:
        parsed = int(text)
    except (TypeError, ValueError) as exc:
        raise StrictValidationError(f"{context}: invalid integer {value!r}") from exc
    if text != str(parsed):
        raise StrictValidationError(f"{context}: non-canonical integer {value!r}")
    return parsed


def parse_float(value: Any, context: str) -> float:
    try:
        parsed = float(str(value))
    except (TypeError, ValueError) as exc:
        raise StrictValidationError(f"{context}: invalid number {value!r}") from exc
    if not math.isfinite(parsed):
        raise StrictValidationError(f"{context}: non-finite number {value!r}")
    return parsed


def assert_close(
    observed: float,
    expected: float,
    context: str,
    *,
    rel_tol: float = REL_TOL,
    abs_tol: float = ABS_TOL,
) -> None:
    if not math.isclose(observed, expected, rel_tol=rel_tol, abs_tol=abs_tol):
        raise StrictValidationError(
            f"{context}: observed {observed:.12g}, expected {expected:.12g}"
        )


def read_csv_exact(
    path: Path, fields: Sequence[str], expected_rows: int
) -> list[dict[str, str]]:
    require_plain_file(path, path.name)
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != tuple(fields):
                raise StrictValidationError(
                    f"{path}: columns={reader.fieldnames!r}, expected={list(fields)!r}"
                )
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise StrictValidationError(f"cannot parse CSV {path}: {exc}") from exc
    if len(rows) != expected_rows:
        raise StrictValidationError(
            f"{path}: found {len(rows)} rows, expected {expected_rows}"
        )
    if any(None in row for row in rows):
        raise StrictValidationError(f"{path}: at least one row has extra columns")
    return rows


def validate_plain_rgb_image(
    path: Path, expected_size: tuple[int, int], context: str
) -> None:
    require_plain_file(path, context)
    try:
        with Image.open(path) as image:
            if image.format != "PNG":
                raise StrictValidationError(
                    f"{context}: expected PNG bytes, found {image.format!r}: {path}"
                )
            if image.mode != "RGB":
                raise StrictValidationError(
                    f"{context}: expected RGB, found {image.mode!r}: {path}"
                )
            if image.size != expected_size:
                raise StrictValidationError(
                    f"{context}: expected {expected_size}, found {image.size}: {path}"
                )
            image.load()
    except StrictValidationError:
        raise
    except (OSError, ValueError, UnidentifiedImageError) as exc:
        raise StrictValidationError(f"unreadable {context} {path}: {exc}") from exc


def validate_image_inventory(
    root: Path,
    expectation: InventoryExpectation,
    *,
    context: str,
    before: datetime | None = None,
    allowed_root_files: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Validate an exact clip/frame tree and return its byte-level inventory."""

    require_plain_directory(root, context)
    children = list(root.iterdir())
    actual_clip_names: set[str] = set()
    actual_root_files: set[str] = set()
    for child in children:
        mode = child.lstat().st_mode
        if stat.S_ISLNK(mode):
            raise StrictValidationError(
                f"{context}: symbolic links are not allowed: {child}"
            )
        if stat.S_ISDIR(mode):
            actual_clip_names.add(child.name)
        elif stat.S_ISREG(mode) and child.name in allowed_root_files:
            actual_root_files.add(child.name)
        else:
            raise StrictValidationError(f"{context}: unexpected root entry: {child}")
    if actual_root_files != set(allowed_root_files):
        raise StrictValidationError(
            f"{context}: allowed root-file mismatch; "
            f"missing={sorted(set(allowed_root_files) - actual_root_files)}, "
            f"extra={sorted(actual_root_files - set(allowed_root_files))}"
        )
    expected_clips = set(expectation.clips)
    if actual_clip_names != expected_clips:
        raise StrictValidationError(
            f"{context}: clip mismatch; "
            f"missing={sorted(expected_clips - actual_clip_names)}, "
            f"extra={sorted(actual_clip_names - expected_clips)}"
        )

    relatives: list[PurePosixPath] = []
    latest_mtime = 0.0
    latest_ctime = 0.0
    deadline = before.timestamp() if before is not None else None
    for clip in expectation.clips:
        clip_dir = root / clip
        expected_names = set(expectation.frame_names[clip])
        actual_names: set[str] = set()
        for path in clip_dir.iterdir():
            record = path.lstat()
            if stat.S_ISLNK(record.st_mode) or not stat.S_ISREG(record.st_mode):
                raise StrictValidationError(
                    f"{context}/{clip}: only regular files are allowed: {path}"
                )
            actual_names.add(path.name)
        if actual_names != expected_names:
            raise StrictValidationError(
                f"{context}/{clip}: frame mismatch; "
                f"missing={sorted(expected_names - actual_names)}, "
                f"extra={sorted(actual_names - expected_names)}"
            )
        for name in expectation.frame_names[clip]:
            if expectation.require_png and not name.endswith(".png"):
                raise StrictValidationError(
                    f"{context}/{clip}: non-PNG expected key {name!r}"
                )
            path = clip_dir / name
            record = path.stat()
            if deadline is not None and (
                record.st_mtime >= deadline or record.st_ctime >= deadline
            ):
                raise StrictValidationError(
                    f"{context}: {path} is not older than preflight.generated_at; "
                    f"mtime={record.st_mtime}, ctime={record.st_ctime}, "
                    f"deadline={deadline}"
                )
            latest_mtime = max(latest_mtime, record.st_mtime)
            latest_ctime = max(latest_ctime, record.st_ctime)
            validate_plain_rgb_image(path, expectation.image_size, context)
            relatives.append(PurePosixPath(clip, name))

    if len(relatives) != expectation.n_frames:
        raise StrictValidationError(
            f"{context}: found {len(relatives)} frames, expected {expectation.n_frames}"
        )
    count, digest = tree_digest(root, relatives)
    if expectation.expected_tree_hash is not None and (
        digest != expectation.expected_tree_hash
    ):
        raise StrictValidationError(
            f"{context}: tree hash mismatch; expected "
            f"{expectation.expected_tree_hash}, observed {digest}"
        )
    return {
        "clips": len(expectation.clips),
        "frames": count,
        "tree_sha256": digest,
        "latest_mtime": latest_mtime,
        "latest_ctime": latest_ctime,
    }


def validate_fair_testset(preflight_time: datetime) -> dict[str, Any]:
    expectation_gt = InventoryExpectation(
        frame_names=EXPECTED_FRAME_NAMES,
        image_size=INPUT_SIZE,
        expected_tree_hash=EXPECTED_GT_TREE_HASH,
    )
    expectation_lq = InventoryExpectation(
        frame_names=EXPECTED_FRAME_NAMES,
        image_size=INPUT_SIZE,
        expected_tree_hash=EXPECTED_LQ_TREE_HASH,
    )
    gt = validate_image_inventory(
        FAIR_GT, expectation_gt, context="fair_testset/GT", before=preflight_time
    )
    lq = validate_image_inventory(
        FAIR_LQ, expectation_lq, context="fair_testset/LQ", before=preflight_time
    )
    if gt["frames"] != lq["frames"] or gt["clips"] != lq["clips"]:
        raise StrictValidationError("GT and LQ inventories differ")
    return {"GT": gt, "LQ": lq}


def expected_top_level_names(schema: str) -> set[str]:
    names = {
        MANIFEST_FILE,
        PREFLIGHT_FILE,
        PROVENANCE_FILE,
        INTERNAL_DRIVER_FILE,
        COMPARISON_FILE,
        COMPARISON_MD,
        CELL_FILE,
        PAIRED_FILE,
        SUMMARY_FILE,
        "inference",
        *(run.metric_file for run in RUNS),
        *(run.infer_log for run in RUNS),
    }
    if schema == SCHEMA_STRICT:
        names.update(
            {
                STRICT_CROSSARCH_FILE,
                *(run.per_frame_file for run in RUNS),
                *(run.runtime_file for run in RUNS),
            }
        )
    return names


def validate_top_level(
    result: Path, manifest_entries: Mapping[str, str], schema: str
) -> None:
    actual = {path.name for path in result.iterdir()}
    expected = expected_top_level_names(schema)
    if actual != expected:
        raise StrictValidationError(
            f"result top-level mismatch; missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    inference_files_per_run = EXPECTED_FRAMES + (
        len(EXPECTED_CLIPS) if schema == SCHEMA_PRELIMINARY else 0
    )
    top_level_files_excluding_manifest = len(expected) - 2
    # ``expected`` contains the one inference directory and SHA256SUMS; every
    # other top-level entry is a regular file represented in the manifest.
    expected_manifest_entries = (
        len(RUNS) * inference_files_per_run
        + top_level_files_excluding_manifest
    )
    if len(manifest_entries) != expected_manifest_entries:
        raise StrictValidationError(
            f"SHA256SUMS lists {len(manifest_entries)} artifacts, "
            f"expected exactly {expected_manifest_entries}"
        )


def validate_video(path: Path, expected_frames: int) -> None:
    require_plain_file(path, "inference video")
    try:
        import cv2
    except ImportError as exc:
        raise StrictValidationError(
            "OpenCV is required to validate the 120 inference videos"
        ) from exc
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise StrictValidationError(f"unreadable inference video: {path}")
        width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        frames = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if (width, height) != VIDEO_SIZE:
            raise StrictValidationError(
                f"{path}: video size {(width, height)}, expected {VIDEO_SIZE}"
            )
        if frames != expected_frames:
            raise StrictValidationError(
                f"{path}: video frame count {frames}, expected {expected_frames}"
            )
        if not math.isfinite(fps) or not math.isclose(
            fps, EXPECTED_FPS, rel_tol=0.0, abs_tol=0.01
        ):
            raise StrictValidationError(
                f"{path}: video fps {fps!r}, expected {EXPECTED_FPS}"
            )
    finally:
        capture.release()


def validate_inference_outputs(result: Path, schema: str) -> dict[str, Any]:
    inference = result / "inference"
    require_plain_directory(inference, "inference directory")
    actual_runs = {path.name for path in inference.iterdir()}
    expected_runs = {run.name for run in RUNS}
    if actual_runs != expected_runs:
        raise StrictValidationError(
            f"inference roots mismatch; missing={sorted(expected_runs - actual_runs)}, "
            f"extra={sorted(actual_runs - expected_runs)}"
        )

    output_expectation = InventoryExpectation(
        frame_names=EXPECTED_FRAME_NAMES,
        image_size=OUTPUT_SIZE,
    )
    for run in RUNS:
        run_dir = inference / run.name
        require_plain_directory(run_dir, f"output root {run.name}")
        if {path.name for path in run_dir.iterdir()} != {"test_results_15_20000"}:
            raise StrictValidationError(
                f"{run_dir}: expected only test_results_15_20000"
            )
        result_root = run_dir / "test_results_15_20000"
        require_plain_directory(result_root, f"result root {run.name}")
        if {path.name for path in result_root.iterdir()} != {"LQ"}:
            raise StrictValidationError(f"{result_root}: expected only LQ")
        lq_root = result_root / "LQ"
        require_plain_directory(lq_root, f"output frames {run.name}")

        actual_lq_names = {path.name for path in lq_root.iterdir()}
        video_names = (
            {f"{clip}.avi" for clip in EXPECTED_CLIPS}
            if schema == SCHEMA_PRELIMINARY
            else set()
        )
        expected_lq_names = set(EXPECTED_CLIPS) | video_names
        if actual_lq_names != expected_lq_names:
            raise StrictValidationError(
                f"{lq_root}: output/video mismatch; "
                f"missing={sorted(expected_lq_names - actual_lq_names)}, "
                f"extra={sorted(actual_lq_names - expected_lq_names)}"
            )
        validate_image_inventory(
            lq_root,
            output_expectation,
            context=f"inference/{run.name}",
            allowed_root_files=frozenset(video_names),
        )
        if schema == SCHEMA_PRELIMINARY:
            for clip in EXPECTED_CLIPS:
                validate_video(
                    lq_root / f"{clip}.avi", len(EXPECTED_FRAME_NAMES[clip])
                )
    videos_per_root = (
        len(EXPECTED_CLIPS) if schema == SCHEMA_PRELIMINARY else 0
    )
    return {
        "roots": len(RUNS),
        "frames_per_root": EXPECTED_FRAMES,
        "videos_per_root": videos_per_root,
        "total_frames": len(RUNS) * EXPECTED_FRAMES,
        "total_videos": len(RUNS) * videos_per_root,
    }


def reject_error_markers(text: str, context: str) -> None:
    for pattern in ERROR_PATTERNS:
        match = pattern.search(text)
        if match:
            raise StrictValidationError(
                f"{context}: error marker {match.group(0)!r} at offset {match.start()}"
            )


def read_text_file(path: Path, context: str) -> str:
    require_plain_file(path, context)
    try:
        return path.read_text(encoding="utf-8", errors="strict")
    except (OSError, UnicodeError) as exc:
        raise StrictValidationError(f"cannot read {context} {path}: {exc}") from exc


def expected_strict_inference_command(
    run: Run, staging_output: str
) -> list[str]:
    return [
        str(EVALUATION_PYTHON),
        "VP_code/test.py",
        "--name",
        run.name,
        "--model_name",
        "RNN_Swin_4",
        "--which_iter",
        str(EXPECTED_ITERATION),
        "--input_video_url",
        str(FAIR_LQ),
        "--gt_video_url",
        str(FAIR_GT),
        "--temporal_length",
        "15",
        "--temporal_stride",
        "3",
        "--save_place",
        str(Path(staging_output) / "inference"),
        "--config_path",
        str((PROJECT / "zBringing-Old-Films-Back-to-Life" / "configs" / f"{run.name}.yaml").resolve()),
        "--model_path",
        str(
            (
                RTN_OUTPUT
                / run.name
                / "models"
                / f"net_G_{EXPECTED_ITERATION:05d}.pth"
            ).resolve()
        ),
        "--strict-fullref",
        "--runtime_provenance",
        str(Path(staging_output) / run.runtime_file),
    ]


def validate_inference_logs(
    result: Path, schema: str, preflight: Mapping[str, Any]
) -> dict[str, Any]:
    actual_logs = {path.name for path in result.glob("infer_*.log")}
    expected_logs = {run.infer_log for run in RUNS}
    if actual_logs != expected_logs:
        raise StrictValidationError(
            f"inference-log mismatch; missing={sorted(expected_logs - actual_logs)}, "
            f"extra={sorted(actual_logs - expected_logs)}"
        )
    for run in RUNS:
        path = result / run.infer_log
        text = read_text_file(path, f"inference log {run.label}")
        reject_error_markers(text, f"inference log {run.label}")
        first_line = text.splitlines()[0] if text.splitlines() else ""
        if not first_line.startswith("cmd: "):
            raise StrictValidationError(f"{path}: first line is not a command")
        if schema == SCHEMA_STRICT:
            evaluation = preflight.get("evaluation")
            staging_output = (
                evaluation.get("staging_output")
                if isinstance(evaluation, Mapping)
                else None
            )
            if not isinstance(staging_output, str):
                raise StrictValidationError(
                    "strict preflight evaluation lacks staging_output"
                )
            try:
                logged_command = shlex.split(first_line[len("cmd: ") :])
            except ValueError as exc:
                raise StrictValidationError(
                    f"{path}: invalid logged inference command: {exc}"
                ) from exc
            expected_command = expected_strict_inference_command(
                run, staging_output
            )
            if logged_command != expected_command:
                raise StrictValidationError(
                    f"{path}: strict inference command differs from contract"
                )
        required_fragments = (
            "cmd: ",
            "VP_code/test.py",
            f"--name {run.name}",
            "--model_name RNN_Swin_4",
            "--which_iter 20000",
            f"--input_video_url {FAIR_LQ}",
            f"--gt_video_url {FAIR_GT}",
            "--temporal_length 15",
            "--temporal_stride 3",
            "Finish loading model ...",
            "Finish loading dataset ...",
            "Number of test videos: 20",
            f"Validation on {FAIR_LQ}",
            "# PSNR:",
            "# SSIM:",
        )
        if schema == SCHEMA_STRICT:
            required_fragments += (
                "--strict-fullref",
                "--config_path",
                "--model_path",
                "--runtime_provenance",
            )
        missing = [fragment for fragment in required_fragments if fragment not in text]
        if missing:
            raise StrictValidationError(
                f"{path}: missing completion evidence {missing}"
            )
        for metric_name in ("PSNR", "SSIM"):
            values = re.findall(
                rf"#\s*{metric_name}:\s*([^\s]+)", text, flags=re.IGNORECASE
            )
            if len(values) != 1:
                raise StrictValidationError(
                    f"{path}: expected one logged {metric_name}, found {values}"
                )
            parse_float(values[0], f"{path}:{metric_name}")
    return {"logs": len(RUNS), "test_videos_declared_per_log": EXPECTED_CLIPS.__len__()}


def expected_evaluation_command(staging_output: str, schema: str) -> list[str]:
    command = [
        str(EVALUATION_PYTHON),
        str(FAIR_EVALUATOR),
        "--iter",
        str(EXPECTED_ITERATION),
        "--out",
        staging_output,
        "--only",
        "E19_",
        "--no-noref",
        "--extra-cells",
    ]
    command.extend(
        f"rtn:{run.label}:{(RTN_OUTPUT / run.name).resolve()}" for run in RUNS
    )
    if schema == SCHEMA_STRICT:
        command.extend(
            [
                "--strict-fullref",
                "--fair-manifest",
                str(FAIR_MANIFEST.resolve()),
                "--expected-labels",
                ",".join(run.label for run in RUNS),
                "--testset",
                str(FAIR_ROOT.resolve()),
                "--device",
                "cuda",
                "--eval-frames",
                "0",
            ]
        )
    return command


def validate_internal_driver(
    result: Path, preflight: Mapping[str, Any], schema: str
) -> dict[str, Any]:
    path = result / INTERNAL_DRIVER_FILE
    text = read_text_file(path, "internal evaluation driver log")
    reject_error_markers(text, "internal evaluation driver log")
    evaluation = preflight.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise StrictValidationError("preflight.evaluation is not an object")
    actual_command = evaluation.get("actual_command")
    staging_output = evaluation.get("staging_output")
    if not isinstance(actual_command, str) or not isinstance(staging_output, str):
        raise StrictValidationError(
            "preflight evaluation lacks actual_command/staging_output"
        )
    try:
        parsed_command = shlex.split(actual_command)
    except ValueError as exc:
        raise StrictValidationError(f"invalid preflight actual_command: {exc}") from exc
    expected_command = expected_evaluation_command(staging_output, schema)
    if parsed_command != expected_command:
        raise StrictValidationError(
            "preflight actual_command differs from the frozen six-cell command"
        )
    first_line = text.splitlines()[0] if text.splitlines() else ""
    if first_line != "command: " + actual_command:
        raise StrictValidationError(
            f"{path}: first command line does not match provenance"
        )
    environment_line = (
        "environment overrides: RTN_FRAME_INDEX=correct_window RTN_PRECOMPUTED_LQ=0"
    )
    if environment_line not in text:
        raise StrictValidationError(f"{path}: missing fixed evaluation environment")

    headings = re.findall(
        r"^\[full-ref\]\s+rtn/(E19_[A-Z]+_S\d+)\s+\.\.\.$", text, re.MULTILINE
    )
    if tuple(headings) != tuple(run.label for run in RUNS):
        raise StrictValidationError(
            f"{path}: full-reference headings {headings!r} do not match "
            f"{[run.label for run in RUNS]!r}"
        )
    return_codes = [int(value) for value in re.findall(r"inferencia rc=(\d+)", text)]
    if return_codes != [0] * len(RUNS):
        raise StrictValidationError(
            f"{path}: expected six inference rc=0 records, found {return_codes}"
        )
    if "[no-ref]" in text or "comparison_crossarch_noref" in text:
        raise StrictValidationError(f"{path}: unexpected no-reference evaluation")
    if f"[ok] full-ref -> {Path(staging_output) / COMPARISON_MD}" not in text:
        raise StrictValidationError(
            f"{path}: missing full-reference completion heading"
        )
    return {
        "full_reference_headings": len(headings),
        "return_codes_zero": len(return_codes),
    }


def validate_external_driver(path: Path, result: Path) -> dict[str, Any]:
    path = absolute_without_resolving(path)
    text = read_text_file(path, "external driver log")
    reject_error_markers(text, "external driver log")
    return_codes = [int(value) for value in re.findall(r"inferencia rc=(\d+)", text)]
    if return_codes and any(value != 0 for value in return_codes):
        raise StrictValidationError(
            f"{path}: nonzero inference return code(s) {return_codes}"
        )
    headings = re.findall(r"^\[full-ref\]\s+rtn/(E19_[A-Z]+_S\d+)", text, re.MULTILINE)
    if headings and tuple(headings) != tuple(run.label for run in RUNS):
        raise StrictValidationError(
            f"{path}: partial or reordered full-reference headings {headings}"
        )
    publish_markers = [
        line
        for line in text.splitlines()
        if line.startswith("[OK] E19 evaluation published atomically:")
    ]
    if publish_markers and publish_markers != [
        f"[OK] E19 evaluation published atomically: {result}"
    ]:
        raise StrictValidationError(
            f"{path}: publication marker does not identify {result}"
        )
    if not headings and not publish_markers:
        raise StrictValidationError(
            f"{path}: no E19 evaluator headings or atomic publication marker"
        )
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "full_reference_headings_if_present": len(headings),
        "return_codes_if_present": len(return_codes),
        "atomic_publish_marker_if_present": len(publish_markers),
    }


def expected_direction(metric: str) -> str:
    return "higher" if HIGHER_IS_BETTER[metric] else "lower"


def direction_from_oriented(value: float) -> str:
    if value > 0:
        return "window_better"
    if value < 0:
        return "legacy_better"
    return "tie"


def validate_per_cell_metrics(
    result: Path,
) -> tuple[
    dict[tuple[str, int, str], float],
    dict[str, dict[str, float]],
    dict[str, dict[str, dict[str, float]]],
]:
    actual = {path.name for path in result.glob("per_cell_*.csv")}
    expected = {run.metric_file for run in RUNS}
    if actual != expected:
        raise StrictValidationError(
            f"per-cell files mismatch; missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    means: dict[tuple[str, int, str], float] = {}
    means_by_label: dict[str, dict[str, float]] = {}
    clip_values_by_label: dict[str, dict[str, dict[str, float]]] = {}
    for run in RUNS:
        rows = read_csv_exact(result / run.metric_file, PER_CELL_FIELDS, 20)
        clips = [row["clip"] for row in rows]
        if tuple(clips) != EXPECTED_CLIPS:
            raise StrictValidationError(
                f"{run.metric_file}: clip order/inventory {clips!r}, "
                f"expected {EXPECTED_CLIPS!r}"
            )
        values = {metric: [] for metric in METRICS}
        clip_values_by_label[run.label] = {}
        for row_number, row in enumerate(rows, start=2):
            clip_values_by_label[run.label][row["clip"]] = {}
            for metric in METRICS:
                value = parse_float(
                    row[metric],
                    f"{run.metric_file}:{row_number}:{metric}",
                )
                values[metric].append(value)
                clip_values_by_label[run.label][row["clip"]][metric] = value
        means_by_label[run.label] = {}
        for metric in METRICS:
            mean_value = statistics.fmean(values[metric])
            means[(run.arm, run.seed, metric)] = mean_value
            means_by_label[run.label][metric] = mean_value
    return means, means_by_label, clip_values_by_label


def expected_frame_keys() -> tuple[tuple[str, str], ...]:
    return tuple(
        (clip, Path(name).stem)
        for clip in EXPECTED_CLIPS
        for name in EXPECTED_FRAME_NAMES[clip]
    )


def strict_preflight_run(
    preflight: Mapping[str, Any], run: Run
) -> Mapping[str, Any]:
    runs = preflight.get("runs")
    if not isinstance(runs, list):
        raise StrictValidationError("preflight.runs is not a list")
    matches = [
        item
        for item in runs
        if isinstance(item, Mapping) and item.get("name") == run.name
    ]
    if len(matches) != 1:
        raise StrictValidationError(
            f"preflight.runs has {len(matches)} records for {run.name}"
        )
    return matches[0]


def validate_runtime_sidecar(
    result: Path,
    run: Run,
    preflight: Mapping[str, Any],
    reference_flags: Mapping[str, Any] | None,
) -> Mapping[str, Any]:
    path = result / run.runtime_file
    runtime = load_json(path, f"runtime provenance {run.label}")
    if not isinstance(runtime, Mapping):
        raise StrictValidationError(f"{path}: expected a JSON object")
    expected_keys = {
        "schema",
        "config",
        "checkpoint",
        "loaded_model_state_sha256",
        "runtime_flags",
        "environment",
        "temporal_length",
        "temporal_stride",
        "output_geometry",
        "inventory",
    }
    if set(runtime) != expected_keys:
        raise StrictValidationError(
            f"{path}: runtime fields differ; "
            f"missing={sorted(expected_keys - set(runtime))}, "
            f"extra={sorted(set(runtime) - expected_keys)}"
        )
    if runtime.get("schema") != "rtn-strict-fullref-runtime-v1":
        raise StrictValidationError(f"{path}: wrong runtime schema")
    if runtime.get("temporal_length") != 15 or runtime.get("temporal_stride") != 3:
        raise StrictValidationError(f"{path}: temporal inference settings differ")
    if runtime.get("inventory") != {
        "n_clips": len(EXPECTED_CLIPS),
        "n_frames": EXPECTED_FRAMES,
    }:
        raise StrictValidationError(f"{path}: output inventory declaration differs")
    if runtime.get("output_geometry") != {
        "width": OUTPUT_SIZE[0],
        "height": OUTPUT_SIZE[1],
        "channels": 3,
    }:
        raise StrictValidationError(f"{path}: output geometry declaration differs")

    run_preflight = strict_preflight_run(preflight, run)
    for field in ("config", "checkpoint"):
        observed = runtime.get(field)
        frozen = run_preflight.get(field)
        if not isinstance(observed, Mapping) or not isinstance(frozen, Mapping):
            raise StrictValidationError(f"{path}: missing {field} identity")
        if set(observed) != {"path", "sha256"}:
            raise StrictValidationError(f"{path}: {field} fields differ")
        if observed.get("path") != frozen.get("path") or observed.get(
            "sha256"
        ) != frozen.get("sha256"):
            raise StrictValidationError(
                f"{path}: {field} identity/hash differs from preflight"
            )

    state_hash = runtime.get("loaded_model_state_sha256")
    if not isinstance(state_hash, str) or not SHA256_RE.fullmatch(state_hash):
        raise StrictValidationError(f"{path}: invalid loaded-model state hash")
    environment = runtime.get("environment")
    expected_environment_keys = {
        "RTN_FRAME_INDEX",
        "RTN_PRECOMPUTED_LQ",
        "CUDA_VISIBLE_DEVICES",
    }
    if not isinstance(environment, Mapping) or set(environment) != (
        expected_environment_keys
    ):
        raise StrictValidationError(f"{path}: runtime environment fields differ")
    if (
        environment.get("RTN_FRAME_INDEX") != "correct_window"
        or environment.get("RTN_PRECOMPUTED_LQ") != "0"
    ):
        raise StrictValidationError(f"{path}: evaluation environment differs")

    flags = runtime.get("runtime_flags")
    expected_flag_keys = {
        "torch_version",
        "cuda_runtime",
        "cuda_available",
        "cudnn_version",
        "cudnn_benchmark",
        "cudnn_deterministic",
        "cudnn_allow_tf32",
        "cuda_matmul_allow_tf32",
    }
    if not isinstance(flags, Mapping) or set(flags) != expected_flag_keys:
        raise StrictValidationError(f"{path}: CUDA/cuDNN/TF32 fields differ")
    if flags.get("cuda_available") is not True:
        raise StrictValidationError(f"{path}: CUDA was not available")
    for field in (
        "cudnn_benchmark",
        "cudnn_deterministic",
        "cudnn_allow_tf32",
        "cuda_matmul_allow_tf32",
    ):
        if flags.get(field) not in (True, False, None):
            raise StrictValidationError(f"{path}: invalid runtime flag {field}")
    if reference_flags is not None and dict(flags) != dict(reference_flags):
        raise StrictValidationError(f"{path}: runtime flags differ across cells")
    return flags


def validate_strict_per_frame_metrics(
    result: Path,
    per_clip: Mapping[str, Mapping[str, Mapping[str, float]]],
    preflight: Mapping[str, Any],
) -> tuple[dict[str, Any], Mapping[str, Any]]:
    actual = {path.name for path in result.glob("per_frame_*.csv")}
    expected = {run.per_frame_file for run in RUNS}
    if actual != expected:
        raise StrictValidationError(
            f"per-frame files mismatch; missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    expected_keys = expected_frame_keys()
    reference_flags: Mapping[str, Any] | None = None
    for run in RUNS:
        rows = read_csv_exact(
            result / run.per_frame_file, PER_FRAME_FIELDS, EXPECTED_FRAMES
        )
        keys = tuple((row["clip"], row["frame"]) for row in rows)
        if keys != expected_keys:
            expected_set = set(expected_keys)
            actual_set = set(keys)
            raise StrictValidationError(
                f"{run.per_frame_file}: frame key/order mismatch; "
                f"missing={sorted(expected_set - actual_set)[:5]}, "
                f"extra={sorted(actual_set - expected_set)[:5]}, "
                f"duplicates={len(keys) - len(actual_set)}"
            )
        frame_values: dict[str, dict[str, list[float]]] = {
            clip: {metric: [] for metric in METRICS}
            for clip in EXPECTED_CLIPS
        }
        for row_number, row in enumerate(rows, start=2):
            clip = row["clip"]
            frame = row["frame"]
            expected_output = f"LQ/{clip}/{frame}.png"
            expected_gt = f"{clip}/{frame}.png"
            if row["output_relpath"] != expected_output:
                raise StrictValidationError(
                    f"{run.per_frame_file}:{row_number}: output_relpath="
                    f"{row['output_relpath']!r}, expected {expected_output!r}"
                )
            if row["gt_relpath"] != expected_gt:
                raise StrictValidationError(
                    f"{run.per_frame_file}:{row_number}: gt_relpath="
                    f"{row['gt_relpath']!r}, expected {expected_gt!r}"
                )
            if parse_int(
                row["width"], f"{run.per_frame_file}:{row_number}:width"
            ) != OUTPUT_SIZE[0] or parse_int(
                row["height"], f"{run.per_frame_file}:{row_number}:height"
            ) != OUTPUT_SIZE[1]:
                raise StrictValidationError(
                    f"{run.per_frame_file}:{row_number}: output geometry differs"
                )
            for metric in METRICS:
                frame_values[clip][metric].append(
                    parse_float(
                        row[metric],
                        f"{run.per_frame_file}:{row_number}:{metric}",
                    )
                )

        declared_clips = per_clip.get(run.label)
        if not isinstance(declared_clips, Mapping):
            raise StrictValidationError(
                f"{run.per_frame_file}: missing matching per-cell table"
            )
        for clip in EXPECTED_CLIPS:
            declared_metrics = declared_clips.get(clip)
            if not isinstance(declared_metrics, Mapping):
                raise StrictValidationError(
                    f"{run.metric_file}: missing clip {clip}"
                )
            expected_count = len(EXPECTED_FRAME_NAMES[clip])
            for metric in METRICS:
                values = frame_values[clip][metric]
                if len(values) != expected_count:
                    raise StrictValidationError(
                        f"{run.per_frame_file}: {clip}/{metric} has "
                        f"{len(values)} frames, expected {expected_count}"
                    )
                frame_mean = statistics.fmean(values)
                assert_close(
                    frame_mean,
                    float(declared_metrics[metric]),
                    f"{run.per_frame_file}:{clip}:{metric}/per-cell",
                )
        flags = validate_runtime_sidecar(
            result, run, preflight, reference_flags
        )
        if reference_flags is None:
            reference_flags = flags
    if reference_flags is None:  # defensive; RUNS is non-empty
        raise StrictValidationError("no strict runtime sidecars were validated")
    return (
        {
            "files": len(RUNS),
            "rows_each": EXPECTED_FRAMES,
            "total_rows": len(RUNS) * EXPECTED_FRAMES,
            "finite_metrics_per_row": len(METRICS),
            "frame_to_clip_arithmetic": True,
            "runtime_sidecars": len(RUNS),
        },
        reference_flags,
    )


def expected_strict_fair_record() -> dict[str, Any]:
    keys = [[clip, Path(name).stem] for clip, name in (
        (clip, name)
        for clip in EXPECTED_CLIPS
        for name in EXPECTED_FRAME_NAMES[clip]
    )]
    return {
        "schema": "strict-fair-validation-v1",
        "expected_keys": keys,
        "splits": {
            "lq": {
                "root": str(FAIR_LQ.resolve()),
                "n_clips": len(EXPECTED_CLIPS),
                "n_frames": EXPECTED_FRAMES,
                "tree_sha256": EXPECTED_LQ_TREE_HASH,
            },
            "gt": {
                "root": str(FAIR_GT.resolve()),
                "n_clips": len(EXPECTED_CLIPS),
                "n_frames": EXPECTED_FRAMES,
                "tree_sha256": EXPECTED_GT_TREE_HASH,
            },
        },
    }


def validate_strict_crossarch(
    result: Path, runtime_flags: Mapping[str, Any]
) -> dict[str, Any]:
    path = result / STRICT_CROSSARCH_FILE
    record = load_json(path, STRICT_CROSSARCH_FILE)
    if not isinstance(record, Mapping):
        raise StrictValidationError(f"{path}: expected a JSON object")
    expected_fields = {
        "schema",
        "fair_manifest",
        "fair_preflight",
        "fair_postflight",
        "fair_inputs_unchanged",
        "labels",
        "n_cells",
        "n_clips_per_cell",
        "n_frames_per_cell",
        "reference_resize",
        "runtime_flags_policy",
        "runtime_flags_pre",
        "runtime_flags_post",
    }
    if set(record) != expected_fields:
        raise StrictValidationError(
            f"{path}: fields differ; "
            f"missing={sorted(expected_fields - set(record))}, "
            f"extra={sorted(set(record) - expected_fields)}"
        )
    expected_scalars = {
        "schema": "crossarch-strict-fullref-v1",
        "fair_inputs_unchanged": True,
        "labels": [run.label for run in RUNS],
        "n_cells": len(RUNS),
        "n_clips_per_cell": len(EXPECTED_CLIPS),
        "n_frames_per_cell": EXPECTED_FRAMES,
        "reference_resize": {
            "target": "GT",
            "interpolation": "cv2.INTER_AREA",
            "semantics": "same_as_legacy_Metrics.compute",
        },
        "runtime_flags_policy": (
            "record existing CUDA/cuDNN/TF32 flags; do not alter"
        ),
    }
    for field, expected in expected_scalars.items():
        if record.get(field) != expected:
            raise StrictValidationError(f"{path}: {field} differs")
    manifest = record.get("fair_manifest")
    if not isinstance(manifest, Mapping) or set(manifest) != {"path", "sha256"}:
        raise StrictValidationError(f"{path}: fair_manifest identity differs")
    if manifest.get("path") != str(FAIR_MANIFEST.resolve()) or manifest.get(
        "sha256"
    ) != sha256_file(FAIR_MANIFEST):
        raise StrictValidationError(f"{path}: fair_manifest hash/path differs")
    expected_fair = expected_strict_fair_record()
    if (
        record.get("fair_preflight") != expected_fair
        or record.get("fair_postflight") != expected_fair
    ):
        raise StrictValidationError(
            f"{path}: fair pre/post inventory or hashes differ"
        )
    if (
        record.get("runtime_flags_pre") != dict(runtime_flags)
        or record.get("runtime_flags_post") != dict(runtime_flags)
    ):
        raise StrictValidationError(
            f"{path}: cross-process runtime flags differ from cell sidecars"
        )
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "fair_pre_post_identical": True,
        "runtime_flags_consistent": True,
    }


def validate_comparison(
    result: Path, means_by_label: Mapping[str, Mapping[str, float]]
) -> None:
    rows = read_csv_exact(result / COMPARISON_FILE, COMPARISON_FIELDS, len(RUNS))
    labels = [row["dataset"] for row in rows]
    if tuple(labels) != tuple(run.label for run in RUNS):
        raise StrictValidationError(
            f"{COMPARISON_FILE}: labels/order {labels!r} do not match plan"
        )
    for row_number, (row, run) in enumerate(zip(rows, RUNS), start=2):
        if row["arch"] != "rtn":
            raise StrictValidationError(
                f"{COMPARISON_FILE}:{row_number}: arch={row['arch']!r}"
            )
        if parse_int(row["n_clips"], f"{COMPARISON_FILE}:{row_number}:n_clips") != 20:
            raise StrictValidationError(
                f"{COMPARISON_FILE}:{row_number}: n_clips is not 20"
            )
        if (
            parse_int(row["n_frames"], f"{COMPARISON_FILE}:{row_number}:n_frames")
            != EXPECTED_FRAMES
        ):
            raise StrictValidationError(
                f"{COMPARISON_FILE}:{row_number}: n_frames is not {EXPECTED_FRAMES}"
            )
        for metric in METRICS:
            observed = parse_float(
                row[metric], f"{COMPARISON_FILE}:{row_number}:{metric}"
            )
            expected = means_by_label[run.label][metric]
            assert_close(
                observed,
                expected,
                f"{COMPARISON_FILE}:{row_number}:{metric}/per-cell mean",
                rel_tol=0.0,
                abs_tol=COMPARISON_ABS_TOL,
            )
            if row[metric] != f"{expected:.4f}":
                raise StrictValidationError(
                    f"{COMPARISON_FILE}:{row_number}:{metric}: "
                    f"expected evaluator formatting {f'{expected:.4f}'!r}, "
                    f"found {row[metric]!r}"
                )


def validate_cell_table(
    result: Path, per_cell_means: Mapping[tuple[str, int, str], float]
) -> dict[tuple[str, int, str], float]:
    rows = read_csv_exact(result / CELL_FILE, CELL_FIELDS, 24)
    expected_keys = {(run.arm, run.seed, metric) for run in RUNS for metric in METRICS}
    observed: dict[tuple[str, int, str], float] = {}
    for row_number, row in enumerate(rows, start=2):
        arm = row["arm"]
        seed = parse_int(row["seed"], f"{CELL_FILE}:{row_number}:seed")
        metric = row["metric"]
        key = (arm, seed, metric)
        if key not in expected_keys or key in observed:
            raise StrictValidationError(
                f"{CELL_FILE}:{row_number}: unexpected/duplicate key {key}"
            )
        order_index = parse_int(
            row["order_index"], f"{CELL_FILE}:{row_number}:order_index"
        )
        if order_index != ORDER_INDEX[(arm, seed)]:
            raise StrictValidationError(
                f"{CELL_FILE}:{row_number}: invalid order_index {order_index}"
            )
        expected_label = f"E19_{arm.upper()}_S{seed}"
        if row["label"] != expected_label:
            raise StrictValidationError(
                f"{CELL_FILE}:{row_number}: label={row['label']!r}, "
                f"expected={expected_label!r}"
            )
        if parse_int(row["n_clips"], f"{CELL_FILE}:{row_number}:n_clips") != 20:
            raise StrictValidationError(f"{CELL_FILE}:{row_number}: n_clips is not 20")
        value = parse_float(row["mean_over_clips"], f"{CELL_FILE}:{row_number}:mean")
        assert_close(
            value,
            per_cell_means[key],
            f"{CELL_FILE}:{row_number}/per-cell consistency",
        )
        observed[key] = value
    if set(observed) != expected_keys:
        raise StrictValidationError(
            f"{CELL_FILE}: key mismatch; missing={sorted(expected_keys - set(observed))}"
        )
    expected_order = [(run.arm, run.seed, metric) for run in RUNS for metric in METRICS]
    actual_order = [(row["arm"], int(row["seed"]), row["metric"]) for row in rows]
    if actual_order != expected_order:
        raise StrictValidationError(f"{CELL_FILE}: rows are not in planned order")
    return observed


def validate_paired_table(
    result: Path, means: Mapping[tuple[str, int, str], float]
) -> dict[tuple[int, str], dict[str, Any]]:
    rows = read_csv_exact(result / PAIRED_FILE, PAIRED_FIELDS, 12)
    expected_keys = {(seed, metric) for seed in SEEDS for metric in METRICS}
    observed: dict[tuple[int, str], dict[str, Any]] = {}
    for row_number, row in enumerate(rows, start=2):
        seed = parse_int(row["seed"], f"{PAIRED_FILE}:{row_number}:seed")
        metric = row["metric"]
        key = (seed, metric)
        if key not in expected_keys or key in observed:
            raise StrictValidationError(
                f"{PAIRED_FILE}:{row_number}: unexpected/duplicate key {key}"
            )
        direction = expected_direction(metric)
        if row["better_direction"] != direction:
            raise StrictValidationError(
                f"{PAIRED_FILE}:{row_number}: better_direction mismatch"
            )
        legacy = parse_float(row["legacy_mean"], f"{PAIRED_FILE}:{row_number}:legacy")
        window = parse_float(row["window_mean"], f"{PAIRED_FILE}:{row_number}:window")
        raw = parse_float(
            row["delta_window_minus_legacy"],
            f"{PAIRED_FILE}:{row_number}:delta",
        )
        oriented = parse_float(
            row["improvement_oriented_delta"],
            f"{PAIRED_FILE}:{row_number}:oriented",
        )
        assert_close(
            legacy,
            means[("legacy", seed, metric)],
            f"{PAIRED_FILE}:{row_number}:legacy/cell",
        )
        assert_close(
            window,
            means[("window", seed, metric)],
            f"{PAIRED_FILE}:{row_number}:window/cell",
        )
        expected_raw = window - legacy
        expected_oriented = expected_raw if HIGHER_IS_BETTER[metric] else -expected_raw
        assert_close(raw, expected_raw, f"{PAIRED_FILE}:{row_number}:raw delta")
        assert_close(
            oriented,
            expected_oriented,
            f"{PAIRED_FILE}:{row_number}:oriented delta",
        )
        expected_description = direction_from_oriented(oriented)
        if row["descriptive_direction"] != expected_description:
            raise StrictValidationError(
                f"{PAIRED_FILE}:{row_number}: descriptive_direction mismatch"
            )
        observed[key] = {
            "raw": raw,
            "oriented": oriented,
            "direction": expected_description,
        }
    expected_order = [(seed, metric) for seed in SEEDS for metric in METRICS]
    actual_order = [(int(row["seed"]), row["metric"]) for row in rows]
    if actual_order != expected_order or set(observed) != expected_keys:
        raise StrictValidationError(f"{PAIRED_FILE}: key/order mismatch")
    return observed


def validate_summary_table(
    result: Path, paired: Mapping[tuple[int, str], Mapping[str, Any]]
) -> None:
    rows = read_csv_exact(result / SUMMARY_FILE, SUMMARY_FIELDS, 4)
    if tuple(row["metric"] for row in rows) != METRICS:
        raise StrictValidationError(f"{SUMMARY_FILE}: metric order mismatch")
    for row_number, row in enumerate(rows, start=2):
        metric = row["metric"]
        direction = expected_direction(metric)
        if row["better_direction"] != direction:
            raise StrictValidationError(
                f"{SUMMARY_FILE}:{row_number}: better_direction mismatch"
            )
        if parse_int(
            row["n_paired_seeds"],
            f"{SUMMARY_FILE}:{row_number}:n_paired_seeds",
        ) != len(SEEDS):
            raise StrictValidationError(
                f"{SUMMARY_FILE}:{row_number}: n_paired_seeds mismatch"
            )
        raw = [float(paired[(seed, metric)]["raw"]) for seed in SEEDS]
        oriented = [float(paired[(seed, metric)]["oriented"]) for seed in SEEDS]
        expected_values = {
            "mean_delta_window_minus_legacy": statistics.fmean(raw),
            "sample_sd_delta": statistics.stdev(raw),
            "median_delta": statistics.median(raw),
            "min_delta": min(raw),
            "max_delta": max(raw),
            "mean_improvement_oriented_delta": statistics.fmean(oriented),
        }
        for field, expected in expected_values.items():
            observed = parse_float(row[field], f"{SUMMARY_FILE}:{row_number}:{field}")
            assert_close(
                observed,
                expected,
                f"{SUMMARY_FILE}:{row_number}:{field}",
            )
        counts = {
            "window_better_seeds": sum(value > 0 for value in oriented),
            "ties": sum(value == 0 for value in oriented),
            "legacy_better_seeds": sum(value < 0 for value in oriented),
        }
        for field, expected in counts.items():
            if (
                parse_int(row[field], f"{SUMMARY_FILE}:{row_number}:{field}")
                != expected
            ):
                raise StrictValidationError(
                    f"{SUMMARY_FILE}:{row_number}:{field} mismatch"
                )
        if sum(counts.values()) != len(SEEDS):
            raise StrictValidationError(
                f"{SUMMARY_FILE}:{row_number}: direction counts do not sum to seeds"
            )
        if row["interpretation_scope"] != "descriptive_only_no_inference":
            raise StrictValidationError(
                f"{SUMMARY_FILE}:{row_number}: invalid interpretation_scope"
            )


def validate_tables(
    result: Path, schema: str, preflight: Mapping[str, Any]
) -> dict[str, Any]:
    per_cell, by_label, per_clip = validate_per_cell_metrics(result)
    strict_frame_report: dict[str, Any] | None = None
    strict_crossarch_report: dict[str, Any] | None = None
    if schema == SCHEMA_STRICT:
        strict_frame_report, runtime_flags = validate_strict_per_frame_metrics(
            result, per_clip, preflight
        )
        strict_crossarch_report = validate_strict_crossarch(
            result, runtime_flags
        )
    validate_comparison(result, by_label)
    cell = validate_cell_table(result, per_cell)
    paired = validate_paired_table(result, cell)
    validate_summary_table(result, paired)
    return {
        "per_cell_files": len(RUNS),
        "per_cell_rows_each": len(EXPECTED_CLIPS),
        "comparison_rows": len(RUNS),
        "cell_rows": len(RUNS) * len(METRICS),
        "paired_rows": len(SEEDS) * len(METRICS),
        "summary_rows": len(METRICS),
        "per_frame": strict_frame_report,
        "strict_crossarch": strict_crossarch_report,
        "clip_to_cell_to_paired_arithmetic": True,
    }


#: Set by --snapshot-root. Empty means "read every frozen file where it was
#: recorded", which is the default and the stricter behaviour.
SNAPSHOT_ROOT: Path | None = None


def resolve_frozen(path: Path) -> Path:
    """Where to read a frozen input from, honouring --snapshot-root.

    Only redirects files under a ``treatment_identity`` directory, and only when
    the snapshot actually contains the corresponding relative path. Everything
    else --- results, manifests, metric weights --- is read where it was
    recorded. The hash comparison is unchanged either way: this decides *where*
    to look, never *whether* the bytes must match.
    """
    if SNAPSHOT_ROOT is None:
        return path
    parts = path.parts
    if "treatment_identity" not in parts:
        return path
    # The first occurrence is the project root: the package directory nested
    # inside it is also called treatment_identity, and taking the last match
    # would strip it and look for checks.py at the snapshot's top level.
    index = parts.index("treatment_identity")
    candidate = SNAPSHOT_ROOT.joinpath(*parts[index + 1:])
    return candidate if candidate.is_file() else path


def validate_record_hash(
    record: Mapping[str, Any],
    context: str,
    *,
    allow_empty: bool = False,
) -> None:
    path_value = record.get("path")
    digest = record.get("sha256")
    if not isinstance(path_value, str) or not Path(path_value).is_absolute():
        raise StrictValidationError(f"{context}: invalid absolute path {path_value!r}")
    if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
        raise StrictValidationError(f"{context}: invalid SHA-256 {digest!r}")
    path = resolve_frozen(Path(path_value))
    require_plain_file(path, context, nonempty=not allow_empty)
    if record.get("bytes") != path.stat().st_size:
        raise StrictValidationError(f"{context}: byte count changed for {path}")
    observed = sha256_file(path)
    if observed != digest:
        raise StrictValidationError(
            f"{context}: hash changed for {path}; expected {digest}, observed {observed}"
        )


def validate_fair_manifest_file() -> None:
    manifest = load_json(FAIR_MANIFEST, "strict fair manifest")
    if not isinstance(manifest, Mapping):
        raise StrictValidationError(f"{FAIR_MANIFEST}: expected a JSON object")
    expected_fields = {
        "schema",
        "root",
        "tree_digest_algorithm",
        "clip_frames",
        "n_clips",
        "n_frames_per_split",
        "geometry",
        "gt_tree_sha256",
        "lq_tree_sha256",
    }
    if set(manifest) != expected_fields:
        raise StrictValidationError(f"{FAIR_MANIFEST}: fields differ")
    expected_clip_frames = {
        clip: len(EXPECTED_FRAME_NAMES[clip]) for clip in EXPECTED_CLIPS
    }
    expected_values = {
        "schema": "fair-testset-v1",
        "root": str(FAIR_ROOT),
        "tree_digest_algorithm": (
            "sha256(concat(sorted(relative_posix_path || sha256_file_hex)))"
        ),
        "clip_frames": expected_clip_frames,
        "n_clips": len(EXPECTED_CLIPS),
        "n_frames_per_split": EXPECTED_FRAMES,
        "geometry": {
            "width": INPUT_SIZE[0],
            "height": INPUT_SIZE[1],
            "channels": 3,
            "dtype": "uint8",
        },
        "gt_tree_sha256": EXPECTED_GT_TREE_HASH,
        "lq_tree_sha256": EXPECTED_LQ_TREE_HASH,
    }
    if dict(manifest) != expected_values:
        raise StrictValidationError(
            f"{FAIR_MANIFEST}: frozen benchmark declaration differs"
        )


def validate_strict_preflight_extensions(
    preflight: Mapping[str, Any], frozen_inputs: Mapping[str, str]
) -> set[str]:
    """Validate strict-only source closure and return allowed virtual keys."""

    validate_fair_manifest_file()
    strict_fair = preflight.get("strict_fair_testset")
    if not isinstance(strict_fair, Mapping) or set(strict_fair) != {
        "manifest",
        "splits",
        "expected_clips",
        "expected_frames_per_split",
    }:
        raise StrictValidationError(
            "preflight.strict_fair_testset fields differ"
        )
    manifest_record = strict_fair.get("manifest")
    if not isinstance(manifest_record, Mapping):
        raise StrictValidationError("strict fair manifest record is missing")
    validate_record_hash(manifest_record, "strict fair manifest")
    if manifest_record.get("path") != str(FAIR_MANIFEST.resolve()):
        raise StrictValidationError("strict fair manifest path differs")
    if frozen_inputs.get(str(FAIR_MANIFEST.resolve())) != manifest_record.get(
        "sha256"
    ):
        raise StrictValidationError(
            "strict fair manifest is not frozen consistently"
        )
    if (
        strict_fair.get("expected_clips") != len(EXPECTED_CLIPS)
        or strict_fair.get("expected_frames_per_split") != EXPECTED_FRAMES
    ):
        raise StrictValidationError("strict fair inventory declaration differs")
    splits = strict_fair.get("splits")
    if not isinstance(splits, Mapping) or set(splits) != {"gt", "lq"}:
        raise StrictValidationError("strict fair split records differ")
    expected_splits = {
        "gt": {
            "root": str(FAIR_GT.resolve()),
            "n_files": EXPECTED_FRAMES,
            "manifest_sha256": EXPECTED_GT_TREE_HASH,
        },
        "lq": {
            "root": str(FAIR_LQ.resolve()),
            "n_files": EXPECTED_FRAMES,
            "manifest_sha256": EXPECTED_LQ_TREE_HASH,
        },
    }
    if dict(splits) != expected_splits:
        raise StrictValidationError("strict fair split hashes/inventory differ")

    runtime_assets = preflight.get("runtime_assets")
    if not isinstance(runtime_assets, list) or not runtime_assets:
        raise StrictValidationError("preflight.runtime_assets is empty/not a list")
    asset_paths: set[str] = set()
    for index, record in enumerate(runtime_assets):
        if not isinstance(record, Mapping):
            raise StrictValidationError(
                f"preflight.runtime_assets[{index}] is not an object"
            )
        validate_record_hash(record, f"preflight.runtime_assets[{index}]")
        path = str(record["path"])
        if path in asset_paths:
            raise StrictValidationError("duplicate strict runtime asset")
        asset_paths.add(path)
        if frozen_inputs.get(path) != record["sha256"]:
            raise StrictValidationError(
                f"runtime asset is not frozen consistently: {path}"
            )

    strict_environment = preflight.get("strict_environment")
    expected_environment_fields = {
        "python_version",
        "python_executable",
        "platform",
        "machine",
        "distributions",
        "pip_freeze",
        "pip_freeze_rc",
        "environment_allowlist",
    }
    if not isinstance(strict_environment, Mapping) or set(
        strict_environment
    ) != expected_environment_fields:
        raise StrictValidationError("preflight.strict_environment fields differ")
    python_record = strict_environment.get("python_executable")
    if not isinstance(python_record, Mapping):
        raise StrictValidationError("strict Python executable record is missing")
    validate_record_hash(python_record, "strict Python executable")
    if frozen_inputs.get(python_record["path"]) != python_record["sha256"]:
        raise StrictValidationError(
            "strict Python executable is not frozen consistently"
        )
    if strict_environment.get("pip_freeze_rc") != 0:
        raise StrictValidationError("strict pip freeze did not return rc=0")
    freeze = strict_environment.get("pip_freeze")
    if (
        not isinstance(freeze, list)
        or not freeze
        or freeze != sorted(freeze)
        or len(freeze) != len(set(freeze))
        or any(not isinstance(item, str) or not item for item in freeze)
    ):
        raise StrictValidationError("strict pip freeze is empty/unsorted/duplicated")
    allowlist = strict_environment.get("environment_allowlist")
    if not isinstance(allowlist, Mapping) or set(allowlist) != {
        "CUDA_VISIBLE_DEVICES",
        "RTN_FRAME_INDEX",
        "RTN_PRECOMPUTED_LQ",
        "MKL_THREADING_LAYER",
        "OMP_NUM_THREADS",
        "PYTHONHASHSEED",
    }:
        raise StrictValidationError("strict environment allowlist fields differ")
    distributions = strict_environment.get("distributions")
    expected_distributions = {
        "torch",
        "torchvision",
        "opencv-python",
        "numpy",
        "scikit-image",
        "lpips",
        "piq",
        "Pillow",
        "PyYAML",
        "scipy",
    }
    if not isinstance(distributions, Mapping) or set(
        distributions
    ) != expected_distributions:
        raise StrictValidationError("strict distribution closure differs")
    for name, record in distributions.items():
        if not isinstance(record, Mapping) or set(record) != {
            "name",
            "version",
            "n_files",
            "n_bytes",
            "content_sha256",
        }:
            raise StrictValidationError(
                f"strict distribution record differs: {name}"
            )
        if (
            record.get("name") != name
            or not isinstance(record.get("version"), str)
            or not record["version"]
            or not isinstance(record.get("n_files"), int)
            or record["n_files"] <= 0
            or not isinstance(record.get("n_bytes"), int)
            or record["n_bytes"] <= 0
            or not SHA256_RE.fullmatch(str(record.get("content_sha256", "")))
        ):
            raise StrictValidationError(
                f"invalid strict distribution record: {name}"
            )

    virtual = {
        f"{expected_splits['gt']['root']}::strict-tree-gt": (
            EXPECTED_GT_TREE_HASH
        ),
        f"{expected_splits['lq']['root']}::strict-tree-lq": (
            EXPECTED_LQ_TREE_HASH
        ),
        "environment://strict-stable-v1": canonical_digest(strict_environment),
    }
    for key, expected in virtual.items():
        if frozen_inputs.get(key) != expected:
            raise StrictValidationError(
                f"strict virtual frozen input differs: {key}"
            )
    return set(virtual)


def validate_provenance(
    result: Path, schema: str
) -> tuple[dict[str, Any], dict[str, Any], datetime]:
    provenance = load_json(result / PROVENANCE_FILE, PROVENANCE_FILE)
    preflight_file = load_json(result / PREFLIGHT_FILE, PREFLIGHT_FILE)
    if not isinstance(provenance, dict) or not isinstance(preflight_file, dict):
        raise StrictValidationError("E19 provenance files must contain JSON objects")
    expected_provenance_fields = {
        "schema",
        "generated_at",
        "preflight",
        "postflight_frozen_inputs_digest",
        "input_hashes_unchanged_after_evaluation",
        "metric_files",
        "derived_outputs",
        "statistical_scope",
        "hash_manifest",
    }
    if schema == SCHEMA_STRICT:
        expected_provenance_fields.update(
            {"strict_fullref", "strict_acceptance"}
        )
    if set(provenance) != expected_provenance_fields:
        raise StrictValidationError(
            f"{PROVENANCE_FILE}: fields differ; "
            f"missing={sorted(expected_provenance_fields - set(provenance))}, "
            f"extra={sorted(set(provenance) - expected_provenance_fields)}"
        )
    expected_provenance_schema = next(
        key for key, value in PROVENANCE_SCHEMAS.items() if value == schema
    )
    if provenance.get("schema") != expected_provenance_schema:
        raise StrictValidationError(
            f"{PROVENANCE_FILE}: unexpected schema {provenance.get('schema')!r}"
        )
    preflight = provenance.get("preflight")
    if not isinstance(preflight, dict) or preflight != preflight_file:
        raise StrictValidationError(
            "embedded preflight does not exactly equal e19_preflight_provenance.json"
        )
    if preflight.get("schema") != PREFLIGHT_SCHEMAS[schema]:
        raise StrictValidationError(
            f"preflight schema is not {PREFLIGHT_SCHEMAS[schema]}"
        )
    if schema == SCHEMA_STRICT:
        expected_preflight_fields = {
            "schema",
            "generated_at",
            "deep_hashes",
            "claim_scope",
            "planned_order",
            "frozen_manifests",
            "runs",
            "code",
            "runtime_assets",
            "strict_fair_testset",
            "strict_environment",
            "git",
            "known_provenance_limitations",
            "evaluation",
            "frozen_inputs",
            "frozen_inputs_digest",
        }
        if set(preflight) != expected_preflight_fields:
            raise StrictValidationError(
                "strict preflight fields differ; "
                f"missing={sorted(expected_preflight_fields - set(preflight))}, "
                f"extra={sorted(set(preflight) - expected_preflight_fields)}"
            )
    if preflight.get("deep_hashes") is not True:
        raise StrictValidationError("preflight.deep_hashes is not true")
    if preflight.get("claim_scope") != (
        "3 paired seeds; full-reference fair_testset; descriptive deltas only"
    ):
        raise StrictValidationError("preflight.claim_scope differs from contract")
    preflight_time = parse_iso_datetime(
        preflight.get("generated_at"), "preflight.generated_at"
    )
    provenance_time = parse_iso_datetime(
        provenance.get("generated_at"), "provenance.generated_at"
    )
    if provenance_time < preflight_time:
        raise StrictValidationError(
            "provenance.generated_at predates preflight.generated_at"
        )

    expected_plan = [
        {
            "order_index": run.order_index,
            "arm": run.arm,
            "seed": run.seed,
            "name": run.name,
            "label": run.label,
        }
        for run in RUNS
    ]
    if preflight.get("planned_order") != expected_plan:
        raise StrictValidationError("preflight.planned_order differs from six-run plan")
    runs = preflight.get("runs")
    if not isinstance(runs, list) or len(runs) != len(RUNS):
        raise StrictValidationError("preflight.runs is not the exact six-run list")
    for item, run in zip(runs, RUNS):
        if not isinstance(item, dict):
            raise StrictValidationError(f"preflight run {run.name} is not an object")
        if schema == SCHEMA_STRICT:
            expected_run_fields = {
                "name",
                "label",
                "arm",
                "seed",
                "order_index",
                "expected_treatment_env",
                "config",
                "certificate",
                "checkpoint_path",
                "completion_log_path",
                "shallow_valid",
                "checkpoint",
                "completion_log",
            }
            if set(item) != expected_run_fields:
                raise StrictValidationError(
                    f"preflight run {run.name}: fields differ"
                )
        expected_identity = {
            "name": run.name,
            "label": run.label,
            "arm": run.arm,
            "seed": run.seed,
            "order_index": run.order_index,
        }
        for key, expected in expected_identity.items():
            if item.get(key) != expected:
                raise StrictValidationError(
                    f"preflight run {run.name}.{key}={item.get(key)!r}, "
                    f"expected {expected!r}"
                )
        expected_env = (
            {"RTN_FRAME_INDEX": "legacy_prefix", "RTN_PRECOMPUTED_LQ": "1"}
            if run.arm == "legacy"
            else {"RTN_FRAME_INDEX": "correct_window", "RTN_PRECOMPUTED_LQ": "1"}
        )
        if item.get("expected_treatment_env") != expected_env:
            raise StrictValidationError(
                f"preflight run {run.name}: treatment environment mismatch"
            )
        if item.get("shallow_valid") is not True:
            raise StrictValidationError(
                f"preflight run {run.name}: shallow_valid is not true"
            )
        for field in ("config", "certificate", "checkpoint", "completion_log"):
            record = item.get(field)
            if not isinstance(record, Mapping):
                raise StrictValidationError(
                    f"preflight run {run.name}: missing {field} record"
                )
            validate_record_hash(record, f"{run.name}.{field}")

    frozen_inputs = preflight.get("frozen_inputs")
    if not isinstance(frozen_inputs, dict) or not frozen_inputs:
        raise StrictValidationError("preflight.frozen_inputs is empty/not an object")
    if list(frozen_inputs) != sorted(frozen_inputs):
        raise StrictValidationError("preflight.frozen_inputs keys are not sorted")
    virtual_inputs = (
        validate_strict_preflight_extensions(preflight, frozen_inputs)
        if schema == SCHEMA_STRICT
        else set()
    )
    code_records = preflight.get("code")
    allowed_empty_code_paths = {
        str(record.get("path"))
        for record in code_records
        if isinstance(record, Mapping)
        and record.get("bytes") == 0
        and isinstance(record.get("path"), str)
    } if isinstance(code_records, list) else set()
    for path_text, expected in frozen_inputs.items():
        if path_text in virtual_inputs:
            continue
        if not isinstance(path_text, str) or not Path(path_text).is_absolute():
            raise StrictValidationError(
                f"preflight.frozen_inputs has invalid path {path_text!r}"
            )
        if not isinstance(expected, str) or not SHA256_RE.fullmatch(expected):
            raise StrictValidationError(
                f"preflight.frozen_inputs[{path_text!r}] has invalid hash"
            )
        path = resolve_frozen(Path(path_text))
        require_plain_file(
            path,
            "frozen input",
            nonempty=path_text not in allowed_empty_code_paths,
        )
        observed = sha256_file(path)
        if observed != expected:
            raise StrictValidationError(
                f"frozen input changed: {path}; expected {expected}, observed {observed}"
            )
    for item, run in zip(runs, RUNS):
        for field in ("config", "certificate", "checkpoint", "completion_log"):
            record = item[field]
            if frozen_inputs.get(record["path"]) != record["sha256"]:
                raise StrictValidationError(
                    f"{run.name}.{field} is not represented consistently in "
                    "preflight.frozen_inputs"
                )
    declared_digest = preflight.get("frozen_inputs_digest")
    computed_digest = canonical_digest(frozen_inputs)
    if declared_digest != computed_digest:
        raise StrictValidationError(
            f"frozen_inputs_digest mismatch: declared {declared_digest}, "
            f"computed {computed_digest}"
        )
    if provenance.get("postflight_frozen_inputs_digest") != declared_digest:
        raise StrictValidationError(
            "postflight frozen-input digest differs from preflight"
        )
    if provenance.get("input_hashes_unchanged_after_evaluation") is not True:
        raise StrictValidationError(
            "input_hashes_unchanged_after_evaluation is not true"
        )

    frozen_manifests = preflight.get("frozen_manifests")
    if not isinstance(frozen_manifests, dict) or set(frozen_manifests) != {"gt", "lq"}:
        raise StrictValidationError("preflight.frozen_manifests keys differ")
    for key in ("gt", "lq"):
        record = frozen_manifests[key]
        if not isinstance(record, dict):
            raise StrictValidationError(f"frozen_manifests.{key} is not an object")
        if record.get("n_files") != 24_000:
            raise StrictValidationError(f"frozen_manifests.{key}.n_files is not 24000")
        if not SHA256_RE.fullmatch(str(record.get("manifest_sha256", ""))):
            raise StrictValidationError(
                f"frozen_manifests.{key}: invalid manifest_sha256"
            )
        current = record.get("current_tree")
        if not isinstance(current, dict):
            raise StrictValidationError(f"frozen_manifests.{key}: missing current_tree")
        if current.get("n_files") != record.get("n_files") or current.get(
            "manifest_sha256"
        ) != record.get("manifest_sha256"):
            raise StrictValidationError(
                f"frozen_manifests.{key}: current_tree differs from frozen manifest"
            )
        if frozen_inputs.get(record.get("path")) != record.get("file_sha256"):
            raise StrictValidationError(
                f"frozen_manifests.{key}: manifest file is not frozen consistently"
            )

    code = preflight.get("code")
    if not isinstance(code, list) or not code:
        raise StrictValidationError("preflight.code is empty/not a list")
    code_paths: list[str] = []
    for index, record in enumerate(code):
        if not isinstance(record, Mapping):
            raise StrictValidationError(f"preflight.code[{index}] is not an object")
        validate_record_hash(
            record,
            f"preflight.code[{index}]",
            allow_empty=True,
        )
        code_paths.append(str(record["path"]))
        if frozen_inputs.get(record["path"]) != record["sha256"]:
            raise StrictValidationError(
                f"preflight.code[{index}] is not represented consistently in "
                "preflight.frozen_inputs"
            )
    if len(code_paths) != len(set(code_paths)):
        raise StrictValidationError("preflight.code contains duplicate paths")
    if schema == SCHEMA_STRICT and code_paths != sorted(code_paths):
        raise StrictValidationError("strict preflight.code paths are not sorted")

    represented_inputs = {
        str(record["path"])
        for record in frozen_manifests.values()
        if isinstance(record, Mapping)
    }
    represented_inputs.update(code_paths)
    for item in runs:
        for field in ("config", "certificate", "checkpoint", "completion_log"):
            represented_inputs.add(str(item[field]["path"]))
    if schema == SCHEMA_STRICT:
        represented_inputs.update(virtual_inputs)
        runtime_assets = preflight["runtime_assets"]
        represented_inputs.update(str(item["path"]) for item in runtime_assets)
        strict_fair = preflight["strict_fair_testset"]
        represented_inputs.add(str(strict_fair["manifest"]["path"]))
        represented_inputs.add(
            str(preflight["strict_environment"]["python_executable"]["path"])
        )
    if set(frozen_inputs) != represented_inputs:
        raise StrictValidationError(
            "preflight.frozen_inputs is not the exact declared source closure; "
            f"unrepresented={sorted(set(frozen_inputs) - represented_inputs)}, "
            f"unfrozen={sorted(represented_inputs - set(frozen_inputs))}"
        )

    limitations = preflight.get("known_provenance_limitations")
    if (
        not isinstance(limitations, list)
        or len(limitations) != 2
        or any(not isinstance(item, str) or not item.strip() for item in limitations)
    ):
        raise StrictValidationError(
            "known_provenance_limitations is not the retained two-item list"
        )
    evaluation = preflight.get("evaluation")
    if not isinstance(evaluation, dict):
        raise StrictValidationError("preflight.evaluation is not an object")
    if schema == SCHEMA_STRICT and set(evaluation) != {
        "program",
        "environment_overrides",
        "command_template",
        "full_reference_metrics",
        "no_reference_metrics",
        "expected_clips_per_cell",
        "expected_frames_per_cell",
        "strict_fullref",
        "reference_resize",
        "actual_command",
        "staging_output",
    }:
        raise StrictValidationError("strict preflight.evaluation fields differ")
    expected_evaluation_values = {
        "program": str(FAIR_EVALUATOR),
        "environment_overrides": {
            "RTN_FRAME_INDEX": "correct_window",
            "RTN_PRECOMPUTED_LQ": "0",
        },
        "full_reference_metrics": list(METRICS),
        "no_reference_metrics": False,
        "expected_clips_per_cell": 20,
    }
    if schema == SCHEMA_STRICT:
        expected_evaluation_values.update(
            {
                "expected_frames_per_cell": EXPECTED_FRAMES,
                "strict_fullref": True,
                "reference_resize": {
                    "target": "GT",
                    "interpolation": "cv2.INTER_AREA",
                    "semantics": "unchanged legacy Metrics.compute path",
                },
            }
        )
    for key, expected in expected_evaluation_values.items():
        if evaluation.get(key) != expected:
            raise StrictValidationError(
                f"preflight.evaluation.{key}={evaluation.get(key)!r}, "
                f"expected {expected!r}"
            )

    expected_metric_files = {}
    for run in RUNS:
        record: dict[str, Any] = {
            "label": run.label,
            "path": run.metric_file,
            "n_clips": 20,
        }
        if schema == SCHEMA_STRICT:
            record.update(
                {
                    "n_frames": EXPECTED_FRAMES,
                    "per_frame_path": run.per_frame_file,
                    "runtime_provenance_path": run.runtime_file,
                }
            )
        expected_metric_files[run.name] = record
    if provenance.get("metric_files") != expected_metric_files:
        raise StrictValidationError("provenance.metric_files differs from six-run plan")
    if schema == SCHEMA_STRICT:
        if provenance.get("strict_fullref") is not True:
            raise StrictValidationError("provenance.strict_fullref is not true")
        expected_acceptance = {
            "six_exact_labels": [run.label for run in RUNS],
            "clips_per_cell": len(EXPECTED_CLIPS),
            "frames_per_cell": EXPECTED_FRAMES,
            "per_frame_metrics_finite": True,
            "fair_testset_pre_post_identical": True,
            "config_and_model_paths_explicit": True,
            "numeric_protocol_changed": False,
            "reference_resize": "GT -> output via cv2.INTER_AREA",
            "cuda_cudnn_tf32_flags": (
                "recorded by each runtime sidecar; not modified"
            ),
        }
        if provenance.get("strict_acceptance") != expected_acceptance:
            raise StrictValidationError("provenance.strict_acceptance differs")
    expected_derived = {
        "cell_means": CELL_FILE,
        "paired_seed_deltas": PAIRED_FILE,
        "descriptive_summary": SUMMARY_FILE,
    }
    if provenance.get("derived_outputs") != expected_derived:
        raise StrictValidationError("provenance.derived_outputs differs")
    scope = provenance.get("statistical_scope")
    expected_scope = {
        "unit": "seed",
        "paired_seeds": list(SEEDS),
        "delta_definition": "window_minus_legacy",
        "primary_metric": "LPIPS",
        "inferential_tests": None,
        "confidence_intervals": None,
        "equivalence_claim": None,
    }
    if not isinstance(scope, dict):
        raise StrictValidationError("provenance.statistical_scope is not an object")
    for key, expected in expected_scope.items():
        if scope.get(key) != expected:
            raise StrictValidationError(
                f"statistical_scope.{key}={scope.get(key)!r}, expected {expected!r}"
            )
    if not isinstance(scope.get("note"), str) or not scope["note"].strip():
        raise StrictValidationError("statistical_scope.note is empty")
    if provenance.get("hash_manifest") != (
        "SHA256SUMS (the manifest excludes only itself)"
    ):
        raise StrictValidationError("provenance.hash_manifest differs")
    return provenance, preflight, preflight_time


def atomic_write_json_outside_result(
    path: Path, result: Path, value: Mapping[str, Any]
) -> None:
    target = absolute_without_resolving(path)
    result_real = result.resolve(strict=True)
    parent = target.parent
    require_plain_directory(parent, "sidecar parent")
    parent_real = parent.resolve(strict=True)
    target_real_candidate = parent_real / target.name
    if is_relative_to(target_real_candidate, result_real):
        raise StrictValidationError(
            f"--write-sidecar must be outside result directory: {target}"
        )
    if target.exists() or target.is_symlink():
        mode = target.lstat().st_mode
        if stat.S_ISLNK(mode) or not stat.S_ISREG(mode):
            raise StrictValidationError(
                f"sidecar target is not a replaceable regular file: {target}"
            )

    payload = json.dumps(value, indent=2, sort_keys=True) + "\n"
    descriptor, temporary_text = tempfile.mkstemp(
        prefix=f".{target.name}.tmp-", dir=str(parent)
    )
    temporary = Path(temporary_text)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        directory_descriptor = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if temporary.exists():
            temporary.unlink()


def validate_final(
    result_arg: Path,
    driver_log: Path | None = None,
    requested_schema: str = SCHEMA_AUTO,
) -> dict[str, Any]:
    result = absolute_without_resolving(result_arg)
    reject_staging_path(result)
    require_plain_directory(result, "E19 result")
    if result.resolve(strict=True) != result:
        raise StrictValidationError(
            f"result path traverses a symbolic-link component: {result}"
        )
    manifest_entries = validate_sha256sums(result)
    schema = detect_result_schema(result, requested_schema)
    validate_top_level(result, manifest_entries, schema)
    provenance, preflight, preflight_time = validate_provenance(result, schema)
    fair = validate_fair_testset(preflight_time)
    inference = validate_inference_outputs(result, schema)
    inference_logs = validate_inference_logs(result, schema, preflight)
    internal_driver = validate_internal_driver(result, preflight, schema)
    tables = validate_tables(result, schema, preflight)
    external_driver = (
        validate_external_driver(driver_log, result) if driver_log is not None else None
    )
    return {
        "schema": "e19-strict-validation-v2",
        "status": "PASS",
        "result_contract": schema,
        "validated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "result_dir": str(result),
        "result_manifest": {
            "path": str(result / MANIFEST_FILE),
            "sha256": sha256_file(result / MANIFEST_FILE),
            "entries": len(manifest_entries),
            "exhaustive": True,
        },
        "provenance": {
            "path": str(result / PROVENANCE_FILE),
            "sha256": sha256_file(result / PROVENANCE_FILE),
            "schema": provenance["schema"],
            "preflight_generated_at": preflight["generated_at"],
            "evaluation_generated_at": provenance["generated_at"],
            "frozen_inputs_digest": preflight["frozen_inputs_digest"],
            "input_hashes_unchanged_after_evaluation": True,
        },
        "fair_testset": fair,
        "inference_outputs": inference,
        "inference_logs": inference_logs,
        "internal_driver": internal_driver,
        "tables": tables,
        "external_driver": external_driver,
        "metric_interpretation_performed": False,
    }


def write_test_png(
    path: Path, size: tuple[int, int], colour: tuple[int, int, int]
) -> None:
    image = Image.new("RGB", size, colour)
    image.save(path, format="PNG")


def write_test_manifest(directory: Path) -> None:
    files = sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.name != MANIFEST_FILE
    )
    (directory / MANIFEST_FILE).write_text(
        "".join(
            f"{sha256_file(path)}  {path.relative_to(directory).as_posix()}\n"
            for path in files
        ),
        encoding="utf-8",
    )


def expect_validation_error(action: Any, phrase: str) -> None:
    try:
        action()
    except StrictValidationError as exc:
        if phrase not in str(exc):
            raise AssertionError(
                f"expected error containing {phrase!r}, got {exc!r}"
            ) from exc
    else:
        raise AssertionError(f"expected StrictValidationError containing {phrase!r}")


def run_self_test() -> int:
    """Exercise pure/parameterized checks without reading production or using GPU."""

    with tempfile.TemporaryDirectory(prefix="e19_strict_selftest_") as temporary_text:
        root = Path(temporary_text)
        image_root = root / "images"
        image_root.mkdir()
        frame_names = {
            "000": ("00000000.png", "00000001.png"),
            "001": ("00000000.png",),
        }
        for clip_index, (clip, names) in enumerate(frame_names.items()):
            clip_dir = image_root / clip
            clip_dir.mkdir()
            for frame_index, name in enumerate(names):
                write_test_png(
                    clip_dir / name,
                    (4, 3),
                    (20 * clip_index, 30 * frame_index, 40),
                )
        relatives = tuple(
            PurePosixPath(clip, name)
            for clip, names in frame_names.items()
            for name in names
        )
        count, digest = tree_digest(image_root, relatives)
        assert count == 3 and SHA256_RE.fullmatch(digest)
        expectation = InventoryExpectation(
            frame_names=frame_names,
            image_size=(4, 3),
            expected_tree_hash=digest,
        )
        inventory = validate_image_inventory(
            image_root, expectation, context="synthetic"
        )
        assert inventory["frames"] == 3 and inventory["tree_sha256"] == digest
        write_test_png(image_root / "001" / "extra.png", (4, 3), (0, 0, 0))
        expect_validation_error(
            lambda: validate_image_inventory(
                image_root, expectation, context="synthetic"
            ),
            "frame mismatch",
        )
        (image_root / "001" / "extra.png").unlink()

        artifact = root / "artifact"
        artifact.mkdir()
        (artifact / "a.txt").write_text("alpha\n", encoding="utf-8")
        nested = artifact / "nested"
        nested.mkdir()
        (nested / "b.txt").write_text("beta\n", encoding="utf-8")
        write_test_manifest(artifact)
        entries = validate_sha256sums(artifact)
        assert set(entries) == {"a.txt", "nested/b.txt"}
        original = (artifact / "a.txt").read_text(encoding="utf-8")
        (artifact / "a.txt").write_text("tampered\n", encoding="utf-8")
        expect_validation_error(
            lambda: validate_sha256sums(artifact), "checksum mismatch"
        )
        (artifact / "a.txt").write_text(original, encoding="utf-8")

        sidecar = root / "sidecar.json"
        atomic_write_json_outside_result(
            sidecar, artifact, {"schema": "synthetic", "status": "PASS"}
        )
        assert json.loads(sidecar.read_text(encoding="utf-8"))["status"] == "PASS"
        expect_validation_error(
            lambda: atomic_write_json_outside_result(
                artifact / "inside.json",
                artifact,
                {"schema": "synthetic"},
            ),
            "outside result directory",
        )

        for metric in METRICS:
            raw = 0.25
            oriented = raw if HIGHER_IS_BETTER[metric] else -raw
            expected = "window_better" if oriented > 0 else "legacy_better"
            assert direction_from_oriented(oriented) == expected
            assert expected_direction(metric) == (
                "higher" if HIGHER_IS_BETTER[metric] else "lower"
            )
        assert_close(0.3 - 0.2, 0.1, "synthetic arithmetic")

        schema_dir = root / "schema"
        schema_dir.mkdir()
        (schema_dir / PROVENANCE_FILE).write_text(
            json.dumps({"schema": "e19-strict-fullref-evaluation-v1"}),
            encoding="utf-8",
        )
        assert detect_result_schema(schema_dir) == SCHEMA_STRICT
        expect_validation_error(
            lambda: detect_result_schema(schema_dir, SCHEMA_PRELIMINARY),
            "conflicts with provenance schema",
        )
        duplicate_json = root / "duplicate.json"
        duplicate_json.write_text('{"schema":"one","schema":"two"}\n')
        expect_validation_error(
            lambda: load_json(duplicate_json, "duplicate JSON"),
            "duplicate JSON member",
        )

        strict_tables = root / "strict-tables"
        strict_tables.mkdir()
        frame_keys = expected_frame_keys()
        strict_flags = {
            "torch_version": "synthetic",
            "cuda_runtime": "synthetic",
            "cuda_available": True,
            "cudnn_version": 1,
            "cudnn_benchmark": False,
            "cudnn_deterministic": False,
            "cudnn_allow_tf32": True,
            "cuda_matmul_allow_tf32": False,
        }
        synthetic_preflight: dict[str, Any] = {"runs": []}
        synthetic_clips: dict[str, dict[str, dict[str, float]]] = {}
        for run_index, run in enumerate(RUNS):
            metric_values = {
                "PSNR": 20.0 + run_index,
                "SSIM": 0.7 + run_index * 0.01,
                "LPIPS": 0.3 - run_index * 0.01,
                "DISTS": 0.2 - run_index * 0.01,
            }
            synthetic_clips[run.label] = {
                clip: dict(metric_values) for clip in EXPECTED_CLIPS
            }
            config = {
                "path": f"/synthetic/{run.name}.yaml",
                "sha256": "1" * 64,
            }
            checkpoint = {
                "path": f"/synthetic/{run.name}.pth",
                "sha256": "2" * 64,
            }
            synthetic_preflight["runs"].append(
                {
                    "name": run.name,
                    "config": config,
                    "checkpoint": checkpoint,
                }
            )
            with (strict_tables / run.per_frame_file).open(
                "w", newline="", encoding="utf-8"
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=PER_FRAME_FIELDS)
                writer.writeheader()
                for clip, frame in frame_keys:
                    writer.writerow(
                        {
                            "clip": clip,
                            "frame": frame,
                            "output_relpath": f"LQ/{clip}/{frame}.png",
                            "gt_relpath": f"{clip}/{frame}.png",
                            "width": OUTPUT_SIZE[0],
                            "height": OUTPUT_SIZE[1],
                            **metric_values,
                        }
                    )
            (strict_tables / run.runtime_file).write_text(
                json.dumps(
                    {
                        "schema": "rtn-strict-fullref-runtime-v1",
                        "config": config,
                        "checkpoint": checkpoint,
                        "loaded_model_state_sha256": "3" * 64,
                        "runtime_flags": strict_flags,
                        "environment": {
                            "RTN_FRAME_INDEX": "correct_window",
                            "RTN_PRECOMPUTED_LQ": "0",
                            "CUDA_VISIBLE_DEVICES": None,
                        },
                        "temporal_length": 15,
                        "temporal_stride": 3,
                        "output_geometry": {
                            "width": OUTPUT_SIZE[0],
                            "height": OUTPUT_SIZE[1],
                            "channels": 3,
                        },
                        "inventory": {
                            "n_clips": len(EXPECTED_CLIPS),
                            "n_frames": EXPECTED_FRAMES,
                        },
                    }
                ),
                encoding="utf-8",
            )
        frame_report, observed_flags = validate_strict_per_frame_metrics(
            strict_tables, synthetic_clips, synthetic_preflight
        )
        assert frame_report["total_rows"] == len(RUNS) * EXPECTED_FRAMES
        assert dict(observed_flags) == strict_flags
        first_frame_file = strict_tables / RUNS[0].per_frame_file
        original_frame_text = first_frame_file.read_text(encoding="utf-8")
        first_frame_file.write_text(
            original_frame_text.replace(",0.3,0.2", ",nan,0.2", 1),
            encoding="utf-8",
        )
        expect_validation_error(
            lambda: validate_strict_per_frame_metrics(
                strict_tables, synthetic_clips, synthetic_preflight
            ),
            "non-finite number",
        )

    print(
        "[OK] e19_validate_strict self-test passed: parameterized image "
        "inventory/tree hash, exhaustive SHA256SUMS, tamper rejection, atomic "
        "outside-only sidecar, duplicate-JSON/schema rejection, exact 6 x 1680 "
        "finite per-frame arithmetic, runtime-sidecar consistency, and "
        "metric-orientation arithmetic. Production and staging were not read."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=DEFAULT_RESULT,
        help=f"atomically published E19 directory (default: {DEFAULT_RESULT})",
    )
    parser.add_argument(
        "--driver-log",
        type=Path,
        help="optional external evaluator/tee log to validate read-only",
    )
    parser.add_argument(
        "--schema",
        choices=SCHEMA_CHOICES,
        default=SCHEMA_AUTO,
        help=(
            "result layout contract; auto detects it from frozen provenance "
            "(default: auto)"
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the validation report as JSON",
    )
    parser.add_argument(
        "--write-sidecar",
        type=Path,
        metavar="PATH",
        help="atomically write the report outside --result-dir",
    )
    parser.add_argument(
        "--snapshot-root",
        type=Path,
        metavar="DIR",
        help="read frozen protocol files from an archived snapshot instead of "
             "the working tree. The protocol that certified E19 was version "
             "1.0.2; 1.1.0 changed two of those files to fix a real defect, so "
             "the working tree no longer holds the bytes E19 froze. Point this "
             "at archive/e19_protocol_snapshot_1.0.2 to revalidate the "
             "historical result. Paths are matched by suffix and the hashes are "
             "still checked in full: this redirects where a file is read from, "
             "never whether it must match.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run synthetic CPU-only tests; never inspect production results",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.snapshot_root is not None:
        global SNAPSHOT_ROOT
        root = arguments.snapshot_root.resolve()
        if not root.is_dir():
            print(f"[INVALID ARGUMENTS] --snapshot-root is not a directory: {root}",
                  file=sys.stderr)
            return 64
        SNAPSHOT_ROOT = root
    if arguments.self_test:
        if (
            arguments.driver_log is not None
            or arguments.write_sidecar is not None
            or arguments.json
            or arguments.result_dir != DEFAULT_RESULT
            or arguments.schema != SCHEMA_AUTO
        ):
            print(
                "[INVALID ARGUMENTS] --self-test cannot be combined with "
                "production options",
                file=sys.stderr,
            )
            return 64
        return run_self_test()
    try:
        report = validate_final(
            arguments.result_dir,
            arguments.driver_log,
            requested_schema=arguments.schema,
        )
        if arguments.write_sidecar is not None:
            atomic_write_json_outside_result(
                arguments.write_sidecar,
                absolute_without_resolving(arguments.result_dir),
                report,
            )
        if arguments.json:
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(
                "[OK] strict E19 validation passed: "
                f"{report['result_contract']}, "
                f"{report['result_manifest']['entries']} hashed artifacts, "
                f"{report['fair_testset']['GT']['frames']} GT + "
                f"{report['fair_testset']['LQ']['frames']} LQ inputs, "
                f"{report['inference_outputs']['roots']} exact output roots, "
                f"{report['tables']['cell_rows']}/"
                f"{report['tables']['paired_rows']}/"
                f"{report['tables']['summary_rows']} derived rows."
            )
            print(
                "[SCOPE] Structural/arithmetic validation only; no metric interpretation."
            )
            if arguments.write_sidecar is not None:
                print(
                    f"[OK] atomic sidecar written outside result: "
                    f"{absolute_without_resolving(arguments.write_sidecar)}"
                )
        return 0
    except (OSError, StrictValidationError) as exc:
        print(f"[INVALID E19 RESULT] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
