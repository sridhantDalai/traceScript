"""Train the BiLSTM-CTC trajectory recogniser on synthetic words built from the
UCI Character Trajectories dataset, and evaluate it on held-out characters.

    .venv/Scripts/python scripts/train_recognizer.py --epochs 20

What is (and is not) claimed
  * Train/val/test words are composed from DISJOINT sets of character samples
    (stratified 70/15/15 split of the 2858 samples), all from ONE writer.
  * Reported CER/WER are on synthetic words from held-out samples of that writer,
    under "video-like" degradation (30 Hz, hidden pen state, position noise).
  * Nothing here measures accuracy on camera footage; there is no labelled video data.

Outputs: models/recognizer_bilstm_ctc.pt (+ .json metadata with metrics).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from app.core.decoder import beam_search, cer, greedy, lexicon_scores, wer  # noqa: E402
from app.core.feature_extraction import FEATURE_NAMES, N_FEATURES, trajectory_features  # noqa: E402
from app.core.recognition import BiLSTMCTC, select_device  # noqa: E402
from app.datasets import uci_character_trajectories as uci  # noqa: E402
from app.datasets.synthetic_words import ALPHABET, REAL_WORDS, compose, random_text  # noqa: E402

CHARSET = ALPHABET
C2I = {c: i + 1 for i, c in enumerate(CHARSET)}
ARC_STEP = 0.08


def make_example(text, pools, rng, *, noise=None, train=True):
    w = compose(text, pools, rng, fps=30.0,
                noise_frac=(rng.uniform(0.0, 0.08) if train else 0.0) if noise is None else noise,
                hide_pen=(rng.random() < 0.6) if train else True,
                geometric=train)
    # dataset y is up; trajectory_features expects image convention (y down)
    f = trajectory_features(w.x, -w.y, w.t, w.pen, step=ARC_STEP)
    return f, [C2I[c] for c in text]


def batches(examples, bs, rng):
    """Length-bucketed batches (shuffle → sort within pools of 20 batches → shuffle batches)
    so that padding — which the un-packed BiLSTM sees — stays small."""
    idx = rng.permutation(len(examples))
    pool = bs * 20
    groups = []
    for p in range(0, len(idx), pool):
        sub = sorted(idx[p:p + pool], key=lambda j: len(examples[j][0]))
        groups += [sub[i:i + bs] for i in range(0, len(sub), bs)]
    for g in rng.permutation(len(groups)):
        chunk = [examples[j] for j in groups[g]]
        T = max(len(f) for f, _ in chunk)
        x = np.zeros((len(chunk), T, N_FEATURES), np.float32)
        for k, (f, _) in enumerate(chunk):
            x[k, :len(f)] = f
        lens = torch.tensor([len(f) for f, _ in chunk])
        tg = torch.tensor([c for _, t in chunk for c in t])
        tl = torch.tensor([len(t) for _, t in chunk])
        yield torch.from_numpy(x), lens, tg, tl


def evaluate(model, device, items, lexicon=None, beam=True):
    model.eval()
    refs, hyps_g, hyps_b, lex_hits = [], [], [], 0
    with torch.inference_mode():
        for f, text in items:
            lp = model(torch.from_numpy(f)[None].to(device))[0].cpu().numpy()
            g, _ = greedy(lp, CHARSET)
            b = beam_search(lp, CHARSET, beam=8, top_k=1)[0].text if beam else g
            refs.append(text); hyps_g.append(g); hyps_b.append(b)
            if lexicon:
                top = lexicon_scores(lp, CHARSET, lexicon, top_k=1)
                lex_hits += bool(top and top[0].text == text)
    def agg(hyps):
        tot = sum(len(r) for r in refs)
        from app.core.decoder import edit_distance
        return {"cer": round(sum(edit_distance(r, h) for r, h in zip(refs, hyps)) / tot, 4),
                "word_accuracy": round(float(np.mean([r == h for r, h in zip(refs, hyps)])), 4),
                "wer": round(float(np.mean([wer(r, h) for r, h in zip(refs, hyps)])), 4)}
    out = {"n": len(items), "greedy": agg(hyps_g), "beam": agg(hyps_b),
           "examples": [{"ref": r, "beam": h} for r, h in list(zip(refs, hyps_b))[:12]]}
    if lexicon:
        out["lexicon_top1_accuracy"] = round(lex_hits / len(items), 4)
        out["lexicon_size"] = len(lexicon)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--train-words", type=int, default=4000, help="fresh synthetic words per epoch")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "recognizer_bilstm_ctc.pt")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device, dinfo = select_device(prefer_cuda=not args.cpu)
    print("device", device, dinfo)

    samples = uci.load()
    parts = uci.split_by_sample(samples, seed=args.seed)
    pools = {k: {} for k in parts}
    for k, lst in parts.items():
        for s in lst:
            pools[k].setdefault(s.label, []).append(s)
    print({k: len(v) for k, v in parts.items()}, "character samples")

    erng = np.random.default_rng(1234)  # fixed evaluation sets
    val_items = [(make_example(t, pools["val"], erng, noise=0.03, train=False)[0], t)
                 for t in (random_text(erng) for _ in range(400))]

    hp = {"hidden": 128, "layers": 2, "conv_channels": 64, "dropout": 0.2, "subsample": 2}
    model = BiLSTMCTC(n_features=N_FEATURES, n_classes=len(CHARSET) + 1, **hp).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print("parameters", n_params)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    # bucketing can add a few partial batches per epoch → generous step budget
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * (args.train_words // args.batch + 40))
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
    best, best_state, history = 1e9, None, []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        ex = [make_example(random_text(rng), pools["train"], rng) for _ in range(args.train_words)]
        tot, nb = 0.0, 0
        for x, lens, tg, tl in batches(ex, args.batch, rng):
            x = x.to(device)
            try:
                lp = model(x).transpose(0, 1)  # (T', B, C)
                loss = ctc_loss(lp.float().cpu(), tg, model.output_lengths(lens), tl)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    torch.cuda.empty_cache(); continue
                raise
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step()
            tot += float(loss.detach()); nb += 1
        v = evaluate(model, device, val_items, beam=False)
        history.append({"epoch": ep + 1, "train_loss": round(tot / max(1, nb), 4), "val_cer_greedy": v["greedy"]["cer"]})
        print(f"epoch {ep+1:>2}  loss {tot/max(1,nb):.3f}  val CER(greedy) {v['greedy']['cer']:.3f}  [{time.time()-t0:.0f}s]")
        if v["greedy"]["cer"] < best:
            best = v["greedy"]["cer"]
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)

    # ------------------------------------------------------------- test
    trng = np.random.default_rng(987)
    test_random = [(make_example(t, pools["test"], trng, noise=0.03, train=False)[0], t)
                   for t in (random_text(trng) for _ in range(600))]
    words = [w for w in REAL_WORDS if all(c in C2I for c in w)]
    test_words = [(make_example(w, pools["test"], trng, noise=0.03, train=False)[0], w) for w in words for _ in range(2)]
    metrics = {
        "test_random_strings_noise0.03": evaluate(model, device, test_random),
        "test_real_words_noise0.03": evaluate(model, device, test_words, lexicon=words),
        "noise_sweep_random_strings": {},
    }
    # robustness: CER vs. tracking noise (σ as fraction of x-height), clean geometry, 30 Hz, pen hidden
    for nz in (0.0, 0.03, 0.06, 0.1, 0.15, 0.25):
        r = np.random.default_rng(55)
        items = [(make_example(t, pools["test"], r, noise=nz, train=False)[0], t) for t in (random_text(r) for _ in range(300))]
        metrics["noise_sweep_random_strings"][str(nz)] = evaluate(model, device, items, beam=False)["greedy"]
    print(json.dumps({k: (v if k == "noise_sweep_random_strings" else {kk: vv for kk, vv in v.items() if kk != "examples"})
                      for k, v in metrics.items()}, indent=1))

    meta = {
        "charset": CHARSET, "n_features": N_FEATURES, "feature_names": FEATURE_NAMES, "arc_step": ARC_STEP,
        "hparams": hp, "parameters": n_params,
        "training": {
            "dataset": "UCI Character Trajectories (Williams 2008), CC BY 4.0 — 2858 samples, 20 lowercase letters, 1 writer, WACOM tablet 200 Hz",
            "synthesis": "random letter strings (2–7 chars) composed from training-split character samples with pen-up transits; "
                         "30 Hz resampling, pen state hidden 60% of the time, position noise σ∈[0,0.08] x-height, random slant/rotation/scale",
            "split": "stratified by character sample 70/15/15; test words use only held-out samples",
            "epochs": args.epochs, "words_per_epoch": args.train_words, "device": device,
            "train_seconds": round(time.time() - t0, 1), "history": history,
            "domain_note": "trained on synthetic words from one writer's tablet pen-tip data (20 lowercase letters only); "
                           "accuracy on camera-derived trajectories has not been measured",
        },
        "metrics": metrics,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "meta": meta}, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
