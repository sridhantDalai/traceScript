"""Synthesise word-level online-handwriting trajectories from isolated characters.

Each character sample is scaled to a common x-height, placed to the right of
the previous one with a random gap, and joined by a straight pen-up transit.
Optional degradations simulate camera-derived trajectories:
  * temporal downsampling to the video frame rate (e.g. 30 Hz),
  * isotropic Gaussian position noise (tracking jitter), as a fraction of
    character height,
  * pen state hidden (set to 0.5 = unknown), because a camera usually cannot
    observe paper contact,
  * random rotation / shear / anisotropic scale (writing slant, view angle).

This is a *proxy* benchmark: it measures what the sequence model can decode
from trajectories of a known quality, not accuracy on real video.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .uci_character_trajectories import CharSample

ALPHABET = "abcdeghlmnopqrsuvwyz"  # letters present in the UCI dataset

# Common English words spelled only with the 20 available letters (evaluation lexicon).
REAL_WORDS = sorted(set("""
a an and are as be been but by can come could day do does down each even go good had has he her here him his
how me more most much my no now on one or our over people say she so some such than the then there these
very was way we were what when where who why you your bed bad cab dog cup sun run red word words hello world
name open paper pen pencil read hand under zero glass green yellow brown blue snow rose sand moon dream large
small new old song spoon spade cold warm mouse house horse sheep bread cheese apple garden summer
""".split()))


@dataclass
class WordTrajectory:
    text: str
    x: np.ndarray
    y: np.ndarray
    t: np.ndarray  # seconds
    pen: np.ndarray  # 1 down, 0 up, 0.5 unknown


_REF_H: dict[int, float] = {}


def _char_height(c: CharSample) -> float:
    return float(np.percentile(c.y, 95) - np.percentile(c.y, 5)) or 1.0


def compose(text: str, pools: dict[str, list[CharSample]], rng: np.random.Generator, *,
            fps: float | None = None, noise_frac: float = 0.0, hide_pen: bool = False,
            geometric: bool = True) -> WordTrajectory:
    xs, ys, ts, ps = [], [], [], []
    cursor_x, t_now = 0.0, 0.0
    # reference height: median letter height in this pool (cached per pool object)
    key = id(pools)
    if key not in _REF_H:
        _REF_H[key] = float(np.median([_char_height(c) for lst in pools.values() for c in lst[:5]]))
    ref_h = _REF_H[key]
    prev_end = None
    for ch in text:
        c = pools[ch][rng.integers(len(pools[ch]))]
        k = 1.0 / ref_h
        cx = (c.x - c.x.min()) * k
        cy = c.y * k
        w = cx.max()
        ox = cursor_x
        cx = cx + ox
        if prev_end is not None:  # pen-up transit (straight line, ~80–200 ms)
            n_up = int(rng.integers(16, 40))
            lx = np.linspace(prev_end[0], cx[0], n_up + 2)[1:-1]
            ly = np.linspace(prev_end[1], cy[0], n_up + 2)[1:-1]
            xs.append(lx); ys.append(ly)
            ts.append(t_now + np.arange(1, n_up + 1) * c.dt); ps.append(np.zeros(n_up))
            t_now += n_up * c.dt
        n = len(cx)
        xs.append(cx); ys.append(cy); ts.append(t_now + np.arange(n) * c.dt); ps.append(np.ones(n))
        t_now += n * c.dt
        prev_end = (cx[-1], cy[-1])
        cursor_x = ox + w + rng.uniform(0.08, 0.35)
    x = np.concatenate(xs); y = np.concatenate(ys); t = np.concatenate(ts); p = np.concatenate(ps)

    if geometric:
        ang = np.radians(rng.normal(0, 5)); shear = rng.normal(0, 0.15); sx = rng.uniform(0.85, 1.15)
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) @ np.array([[sx, shear], [0, 1]])
        x, y = R @ np.vstack([x, y])
    if fps:
        grid = np.arange(t[0], t[-1], 1.0 / fps)
        x, y = np.interp(grid, t, x), np.interp(grid, t, y)
        p = p[np.clip(np.searchsorted(t, grid), 0, len(p) - 1)]
        t = grid
    if noise_frac > 0:
        x = x + rng.normal(0, noise_frac, len(x))
        y = y + rng.normal(0, noise_frac, len(y))
    if hide_pen:
        p = np.full(len(x), 0.5)
    return WordTrajectory(text, x, y, t, p)


def random_text(rng: np.random.Generator, min_len: int = 2, max_len: int = 7) -> str:
    n = int(rng.integers(min_len, max_len + 1))
    return "".join(rng.choice(list(ALPHABET), n))
