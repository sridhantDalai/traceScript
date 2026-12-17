import math

import numpy as np
import pytest
import torch

from app.core.decoder import beam_search, cer, ctc_log_likelihood, edit_distance, greedy, lexicon_scores, wer
from app.core.recognition import BiLSTMCTC, Recognizer

CHARSET = "abc"


def _lp(seq, T_per=3, C=4, peak=0.97):
    """Peaky log-probs emitting `seq` (indices, 0 = blank) with blanks between."""
    rows = []
    for k in seq:
        for _ in range(T_per):
            p = np.full(C, (1 - peak) / (C - 1)); p[k] = peak; rows.append(p)
        p = np.full(C, (1 - peak) / (C - 1)); p[0] = peak; rows.append(p)
    return np.log(np.array(rows))


def test_greedy_collapses_repeats_and_blanks():
    text, conf = greedy(_lp([1, 2, 2, 3]), CHARSET)
    assert text == "abbc"  # blanks separate the repeated 'b'
    assert conf > 0.9


def test_beam_search_top_hypothesis():
    hyps = beam_search(_lp([3, 1, 2]), CHARSET, beam=8, top_k=3)
    assert hyps[0].text == "cab"
    assert hyps[0].confidence > 0.5
    assert sum(h.confidence for h in hyps) == pytest.approx(1.0, abs=1e-6)


def test_ctc_likelihood_matches_torch():
    rng = torch.Generator().manual_seed(0)
    lp = torch.randn(30, 6, generator=rng).log_softmax(-1)
    for tgt in ([1, 2, 3], [2, 2], [5], [1, 1, 1, 4]):
        ref = -torch.nn.functional.ctc_loss(lp[:, None], torch.tensor([tgt]), torch.tensor([30]),
                                            torch.tensor([len(tgt)]), reduction="sum").item()
        assert ctc_log_likelihood(lp.numpy(), tgt) == pytest.approx(ref, abs=1e-3)


def test_lexicon_scoring_is_separate_and_ranked():
    lp = _lp([1, 2])
    res = lexicon_scores(lp, CHARSET, ["ab", "ba", "abc", "zzz"])
    assert res[0].text == "ab"
    assert all(h.text != "zzz" for h in res)  # out-of-charset words are ignored


def test_cer_wer():
    assert edit_distance("kitten", "sitting") == 3
    assert cer("abc", "abc") == 0.0 and cer("abcd", "abed") == 0.25
    assert wer("hello world", "hello word") == 0.5


def test_missing_checkpoint(tmp_path):
    r = Recognizer(tmp_path / "missing.pt", prefer_cuda=False)
    st = r.status()
    assert st.state == "no_checkpoint"
    with pytest.raises(RuntimeError):
        r.log_probs(np.zeros((10, 7), np.float32))


def test_corrupt_checkpoint(tmp_path):
    p = tmp_path / "bad.pt"
    p.write_bytes(b"not a checkpoint")
    assert Recognizer(p, prefer_cuda=False).status().state == "load_error"


def test_checkpoint_roundtrip_inference(tmp_path):
    m = BiLSTMCTC(n_features=7, n_classes=4, hidden=16, layers=1, conv_channels=8)
    p = tmp_path / "tiny.pt"
    torch.save({"state_dict": m.state_dict(),
                "meta": {"charset": CHARSET, "n_features": 7,
                         "hparams": {"hidden": 16, "layers": 1, "conv_channels": 8, "dropout": 0.0}}}, p)
    r = Recognizer(p, prefer_cuda=False)
    assert r.status().state == "ready"
    lp = r.log_probs(np.random.default_rng(0).normal(size=(25, 7)).astype(np.float32))
    assert lp.shape == (25, 4)
    assert np.allclose(np.exp(lp).sum(1), 1.0, atol=1e-4)
    assert all(math.isfinite(h.log_prob) for h in beam_search(lp, CHARSET))


def test_checkpoint_appearing_later_is_picked_up(tmp_path):
    p = tmp_path / "late.pt"
    r = Recognizer(p, prefer_cuda=False)
    assert r.status().state == "no_checkpoint"
    m = BiLSTMCTC(n_features=7, n_classes=4, hidden=16, layers=1, conv_channels=8)
    torch.save({"state_dict": m.state_dict(),
                "meta": {"charset": CHARSET, "n_features": 7,
                         "hparams": {"hidden": 16, "layers": 1, "conv_channels": 8, "dropout": 0.0}}}, p)
    assert r.status().state == "ready"
