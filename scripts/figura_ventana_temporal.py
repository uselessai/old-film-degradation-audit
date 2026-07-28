#!/usr/bin/env python
"""Draw the temporal-indexing divergence: which frames each loader actually returns.

The finding is in the tables already, but a table of percentages does not show
what it looks like. Each loader is driven with the protocol's index-encoded clip
--- every pixel of frame *i* equals *i*, so a delivered tensor states its own
provenance --- and we plot the frame indices that came back for eight successive
dataset entries.

A loader that honours its sampling window paints a staircase. A loader that
computes a window and then opens the clip prefix paints the same row eight
times, and the picture of the defect is that flatness.

    python figura_ventana_temporal.py --out ../elsarticle/img/fig_temporal_window.pdf
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
PROTOCOL = Path("/home/laura/02ImproveData/paper/treatment_identity")
REPOS = Path("/home/laura/codigosgithubactuales")
BANK = "/home/laura/02ImproveData/zMambaOFR/noise_data"
N_FRAMES, N_PROBE, NUM_FRAME = 32, 8, 5
SEED = 0          # the seed the temporal_window gate probes with

# (label, repo directory, channels) --- one that repaired the defect, two that did not
PIPELINES = [
    ("RTN", "Bringing-Old-Films-Back-to-Life", 3),
    ("RRTN", "RRTN-old-film-restoration", 1),
    ("MambaOFR", "MambaOFR", 3),
]


def observed(repo: Path, channels: int) -> list[tuple[int, ...]]:
    """Frame indices delivered for each of N_PROBE successive dataset entries."""
    sys.path.insert(0, str(PROTOCOL))
    from adapters.vp_code import VPCodeAdapter
    from treatment_identity import fixtures as fx, seed_all
    from treatment_identity.adapter import LoaderSpec

    ad = VPCodeAdapter(repo.name, repo, texture_bank=BANK, channels=channels)
    work = Path(tempfile.mkdtemp()) / "clip"
    fx.make_pair(work, gt_kind="index", lq_kind="index", n_frames=N_FRAMES)
    loader = ad.build(LoaderSpec(gt_root=work / "GT", lq_root=work / "LQ",
                                 use_precomputed_lq=True, num_frames=NUM_FRAME,
                                 seed=SEED, train=True))
    # Same seed the gate uses, applied at the same point, so the figure and the
    # certificate cannot disagree. They did, before this line existed.
    seed_all(SEED)
    rows = []
    for i in range(N_PROBE):
        s = ad.sample(loader, i)
        arr = np.asarray(s.gt)
        frames = [arr[k] for k in range(arr.shape[0])] if arr.ndim == 4 else [arr]
        rows.append(tuple(fx.decode_index(f) for f in frames))
    return rows


def draw(data: dict[str, list[tuple[int, ...]]], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    # Embed real outlines rather than Type 3 bitmaps: Elsevier production
    # rejects Type 3, and selectable text survives the print pipeline.
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    fig, axes = plt.subplots(1, len(data), figsize=(9.6, 2.9), sharey=True)
    norm = Normalize(0, N_FRAMES - 1)
    cmap = plt.get_cmap("viridis")

    for ax, (name, rows) in zip(np.atleast_1d(axes), data.items()):
        grid = np.array(rows, dtype=float)
        ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        for r in range(grid.shape[0]):
            for c in range(grid.shape[1]):
                v = int(grid[r, c])
                ax.text(c, r, str(v), ha="center", va="center", fontsize=7,
                        color="white" if norm(v) < 0.6 else "black")
        reach = len({v for row in rows for v in row})
        # When every entry returned the same window, no further probe can widen
        # the set and the count is exact; otherwise it is what these eight
        # probes reached at this seed, which is a lower bound.
        exact = len(set(rows)) == 1
        qual = "reachable" if exact else f"reached in {N_PROBE} probes"
        ax.set_title(f"{name}\n{reach}/{N_FRAMES} frames {qual}",
                     fontsize=9, pad=6)
        ax.set_xlabel("position in the requested window", fontsize=8)
        ax.set_xticks(range(NUM_FRAME))
        ax.tick_params(labelsize=7)

    np.atleast_1d(axes)[0].set_ylabel("dataset entry", fontsize=8)
    np.atleast_1d(axes)[0].set_yticks(range(N_PROBE))
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                 ax=np.atleast_1d(axes).tolist(), fraction=0.02, pad=0.015,
                 label="frame index delivered")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=200)
    print(f"wrote {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path,
                    default=Path("/home/laura/02ImproveData/paper/elsarticle/img/"
                                 "fig_temporal_window.pdf"))
    args = ap.parse_args()

    data = {}
    for label, folder, ch in PIPELINES:
        repo = REPOS / folder
        if not repo.exists():
            print(f"skipping {label}: {repo} not found", file=sys.stderr)
            continue
        data[label] = observed(repo, ch)
        uniq = len({v for row in data[label] for v in row})
        print(f"{label:10} {uniq}/{N_FRAMES} frames reachable; "
              f"first two entries {data[label][0]} {data[label][1]}")
    if not data:
        return 2
    draw(data, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
