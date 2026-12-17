"""Sequence recogniser: 1-D conv front-end + BiLSTM + CTC (Graves et al. 2006/2009).

Why this architecture (see RESEARCH.md): online handwriting recognition from
pen trajectories is a sequence-labelling problem without per-sample
alignment; CTC removes the need for character segmentation, and a small
conv+BiLSTM is the standard, data-efficient baseline that fits easily in
4 GB VRAM or on CPU (~0.62 M parameters with the default hyper-parameters). Transformers need far more labelled
data than is available here.

The module never fabricates output: if PyTorch is missing or no trained
checkpoint exists, :meth:`Recognizer.status` says so and inference is refused.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .feature_extraction import N_FEATURES

log = logging.getLogger(__name__)

try:  # torch is optional at import time so the API can still run without it
    import torch
    from torch import nn

    TORCH_OK = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore
    TORCH_OK = False


def select_device(prefer_cuda: bool = True) -> tuple[str, dict]:
    info: dict = {"torch_available": TORCH_OK}
    if not TORCH_OK:
        return "cpu", info
    info["torch_version"] = torch.__version__
    info["cuda_available"] = bool(torch.cuda.is_available())
    if prefer_cuda and torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(cuda_device=p.name, cuda_total_mem_mb=int(p.total_memory / 2**20))
        return "cuda", info
    return "cpu", info


if TORCH_OK:

    class BiLSTMCTC(nn.Module):
        """Conv front-end (with optional stride-``subsample`` temporal downsampling)
        → BiLSTM → linear → log-softmax.

        Sequences are NOT packed: on the CPU build used here, packed LSTMs were
        measured 6–13× slower than plain ones (T=520: 21.8 s vs 1.6 s per
        backward). Training instead buckets batches by length so padding is
        minimal; CTC ignores frames beyond each sequence's length.
        """

        def __init__(self, n_features: int = N_FEATURES, n_classes: int = 27, hidden: int = 128,
                     layers: int = 2, conv_channels: int = 64, dropout: float = 0.2, subsample: int = 1):
            super().__init__()
            self.subsample = subsample
            self.conv = nn.Sequential(
                nn.Conv1d(n_features, conv_channels, 5, padding=2), nn.BatchNorm1d(conv_channels), nn.ReLU(),
                nn.Conv1d(conv_channels, conv_channels, 5, padding=2, stride=subsample), nn.BatchNorm1d(conv_channels), nn.ReLU(),
            )
            self.rnn = nn.LSTM(conv_channels, hidden, num_layers=layers, bidirectional=True,
                               batch_first=True, dropout=dropout if layers > 1 else 0.0)
            self.head = nn.Linear(2 * hidden, n_classes)

        def output_lengths(self, lengths: "torch.Tensor") -> "torch.Tensor":
            return (lengths + self.subsample - 1) // self.subsample if self.subsample > 1 else lengths

        def forward(self, x: "torch.Tensor", lengths: "torch.Tensor | None" = None) -> "torch.Tensor":
            # x: (B, T, F) -> log-probs (B, T', C), T' = ceil(T / subsample)
            h = self.conv(x.transpose(1, 2)).transpose(1, 2).contiguous()
            h, _ = self.rnn(h)
            return self.head(h).log_softmax(-1)


@dataclass
class RecognizerStatus:
    state: str  # "ready" | "no_checkpoint" | "torch_unavailable" | "load_error"
    detail: str
    device: str = "cpu"
    device_info: dict = field(default_factory=dict)
    checkpoint: str | None = None
    meta: dict = field(default_factory=dict)


class Recognizer:
    """Loads ``models/<checkpoint>`` (+ ``.json`` metadata) lazily."""

    def __init__(self, checkpoint_path: Path, prefer_cuda: bool = True):
        self.path = Path(checkpoint_path)
        self.prefer_cuda = prefer_cuda
        self._model = None
        self.meta: dict = {}
        self.charset: str = ""
        self._status: RecognizerStatus | None = None
        self._loaded_mtime: float | None = None

    def _checkpoint_mtime(self) -> float | None:
        try:
            return self.path.stat().st_mtime
        except OSError:
            return None

    def status(self) -> RecognizerStatus:
        # (re)load when first asked, or when the checkpoint file appeared / was replaced since the last load,
        # so a long-running server picks up a newly trained model without a restart.
        if self._status is None or self._checkpoint_mtime() != self._loaded_mtime:
            self._model = None
            self._load()
            self._loaded_mtime = self._checkpoint_mtime()
        assert self._status is not None
        return self._status

    def _load(self) -> None:
        device, info = select_device(self.prefer_cuda)
        if not TORCH_OK:
            self._status = RecognizerStatus("torch_unavailable", "PyTorch is not installed", device, info)
            return
        if not self.path.is_file():
            self._status = RecognizerStatus("no_checkpoint", f"no trained checkpoint at {self.path.name}", device, info)
            return
        try:
            ckpt = torch.load(self.path, map_location="cpu", weights_only=False)
            self.meta = ckpt.get("meta", {})
            self.charset = self.meta["charset"]
            hp = self.meta.get("hparams", {})
            model = BiLSTMCTC(n_features=self.meta.get("n_features", N_FEATURES), n_classes=len(self.charset) + 1, **hp)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            try:
                model.to(device)
            except RuntimeError as exc:  # e.g. CUDA OOM / driver issue → CPU fallback
                log.warning("falling back to CPU: %s", exc)
                device = "cpu"
                model.to(device)
            self._model = model
            self._status = RecognizerStatus("ready", "checkpoint loaded", device, info, self.path.name, self.meta)
        except Exception as exc:  # noqa: BLE001
            self._status = RecognizerStatus("load_error", f"{type(exc).__name__}: {exc}", device, info, self.path.name)

    def log_probs(self, features: np.ndarray) -> np.ndarray:
        """(T, F) features → (T, C+1) log-probabilities (blank = 0)."""
        st = self.status()
        if st.state != "ready":
            raise RuntimeError(f"recogniser not ready: {st.detail}")
        x = torch.from_numpy(np.ascontiguousarray(features, np.float32))[None]
        with torch.inference_mode():
            try:
                out = self._model(x.to(st.device))
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower() and st.device == "cuda":
                    torch.cuda.empty_cache()
                    self._model.to("cpu")
                    st.device = "cpu"
                    out = self._model(x)
                else:
                    raise
        return out[0].float().cpu().numpy()


def write_meta(path: Path, meta: dict) -> None:
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
