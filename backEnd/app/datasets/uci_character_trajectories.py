"""Loader for the UCI "Character Trajectories" dataset (Williams et al., 2006/2008).

Source: https://archive.ics.uci.edu/dataset/175/character+trajectories (CC BY 4.0)
Content: 2858 samples of 20 lowercase letters (a b c d e g h l m n o p q r s u v w y z),
ONE writer, WACOM tablet at 200 Hz, single pen-down stroke per character, stored as
Gaussian-smoothed *velocities* (dx, dy, force). We integrate velocity to position.

Limitations (important for interpreting any result trained on it):
  * single writer → no writer-independent generalisation can be claimed;
  * isolated characters only → words must be synthesised (see synthetic_words.py);
  * pen-tip coordinates in the paper plane from a tablet — NOT camera-derived.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_DIR = Path(__file__).resolve().parents[2] / "datasets" / "external" / "uci_character_trajectories"


@dataclass
class CharSample:
    label: str
    x: np.ndarray  # positions (arbitrary units), y up
    y: np.ndarray
    force: np.ndarray
    dt: float  # seconds


def load(directory: Path = DEFAULT_DIR) -> list[CharSample]:
    import scipy.io as sio

    path = Path(directory) / "mixoutALL_shifted.mat"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Download https://archive.ics.uci.edu/static/public/175/character+trajectories.zip "
            f"and unzip it into {directory}")
    m = sio.loadmat(str(path))
    consts = m["consts"]
    key = [str(k[0]) for k in consts["key"][0, 0][0]]
    labels = consts["charlabels"][0, 0].ravel()
    dt = float(consts["dt"][0, 0].ravel()[0])
    out = []
    for arr, lab in zip(m["mixout"][0], labels):
        vx, vy, f = arr
        # leading zero-padding (from alignment shift) carries no motion; trim it
        nz = np.flatnonzero((np.abs(vx) + np.abs(vy)) > 0)
        if nz.size < 5:
            continue
        s, e = nz[0], nz[-1] + 1
        x = np.cumsum(vx[s:e]); y = np.cumsum(vy[s:e])  # y already points up in tablet coords
        out.append(CharSample(key[lab - 1], x - x[0], y - y[0], f[s:e], dt))
    return out


def split_by_sample(samples: list[CharSample], seed: int = 0, frac=(0.7, 0.15, 0.15)) -> dict[str, list[CharSample]]:
    """Stratified split of *character samples* so that test words are built
    exclusively from character instances never seen during training."""
    rng = np.random.default_rng(seed)
    by: dict[str, list[CharSample]] = {}
    for s in samples:
        by.setdefault(s.label, []).append(s)
    parts = {"train": [], "val": [], "test": []}
    for lab, lst in sorted(by.items()):
        idx = rng.permutation(len(lst))
        n_tr = int(frac[0] * len(lst)); n_va = int(frac[1] * len(lst))
        parts["train"] += [lst[i] for i in idx[:n_tr]]
        parts["val"] += [lst[i] for i in idx[n_tr:n_tr + n_va]]
        parts["test"] += [lst[i] for i in idx[n_tr + n_va:]]
    return parts
