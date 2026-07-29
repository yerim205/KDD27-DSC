#!/usr/bin/env python
"""Stage 1: Static Semantic Layer Localization (Algorithm 1 of the paper).

Masked-reconstruction sensitivity probe. For unlabeled contexts c we build two
teacher-forced sequences
    x_full = [ c  || P_rec || c ]        x_mask = [ c~ || P_rec || c ]
where P_rec = "Repeat the previous context exactly:" and c~ replaces 10% of the
tokens of the first occurrence (never the 4 sink tokens) with uniform vocabulary
draws. For every layer l we project hidden states at sampled reconstruction
positions through the logit lens (final norm + LM head) and measure
    sens(l) = E[ KL( p_full || p_mask ) ]      (forward in bf16, KL in fp32).
The semantic band B is the contiguous K-layer window with the highest mean
sensitivity. Profiling uses the QASPER validation split (first 8 papers with
>=3 questions and >=200 context tokens, truncated to 3,000 tokens); it needs
no questions, labels, or evidence annotations.

Output JSON: {model, n_papers, seeds, mask_frac, sens: {Ein_kl: [L]}, band}.
Reference profiles from the paper are in experiments/profiles/.

Usage:
  python stage1_profiling.py --model Qwen/Qwen3-8B --device cuda:0 \
      --out profiles/recon_divergence_new.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

P_REC = "\n\nRepeat the previous context exactly:\n\n"
N_SINK = 4


def build_corpus(tok, n_papers=8, max_tokens=3000, min_tokens=200, min_qs=3):
    """First `n_papers` QASPER validation papers with >= min_qs questions and
    >= min_tokens context tokens. Returns [(dataset_index, token_ids)]; the
    dataset index seeds the per-paper RNGs (matches the original profiling run,
    which enumerated the raw split)."""
    from datasets import load_dataset
    ds = load_dataset("allenai/qasper", split="validation")
    docs = []
    for pi, ex in enumerate(ds):
        if len(ex.get("qas", {}).get("question", [])) < min_qs:
            continue
        buf = ""
        for text in ([ex.get("title") or "", ex.get("abstract") or ""] +
                     [t for name, paras in zip((ex.get("full_text") or {}).get("section_name") or [],
                                               (ex.get("full_text") or {}).get("paragraphs") or [])
                      for t in [name] + list(paras or [])]):
            text = (text or "").strip()
            if text:
                buf += text + "\n"
        ids = tok.encode(buf, add_special_tokens=False)
        if len(ids) < min_tokens:
            continue
        docs.append((pi, ids[:max_tokens]))
        if len(docs) == n_papers:
            break
    assert len(docs) == n_papers, f"only {len(docs)} usable papers"
    return docs


@torch.no_grad()
def layer_dists(model, ids, positions, dev):
    """Logit-lens distributions at `positions` for every layer: (L, P, V) fp32."""
    out = model(torch.tensor([ids], device=dev), use_cache=False,
                output_hidden_states=True)
    norm = model.model.norm
    head = model.get_output_embeddings()
    pos = torch.tensor(positions, device=dev)
    dists = []
    for hs in out.hidden_states[1:]:                     # hidden after layer l
        h = hs[0, pos]                                   # (P, d) bf16
        logits = head(norm(h)).float()                   # softmax/KL in fp32
        dists.append(torch.log_softmax(logits, dim=-1).cpu())
    del out
    return torch.stack(dists)                            # (L, P, V) log-probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_papers", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--mask_frac", type=float, default=0.1)
    ap.add_argument("--n_positions", type=int, default=512)
    ap.add_argument("--band_size", type=int, default=6)
    ap.add_argument("--out", default="profiles/recon_divergence_new.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="eager",
        device_map=args.device).eval()
    dev = model.device
    prec = tok.encode(P_REC, add_special_tokens=False)
    L = model.config.num_hidden_layers

    docs = build_corpus(tok, args.n_papers)
    kl_sum = np.zeros(L)
    kl_cnt = 0
    for pi, c in docs:
        n = len(c)
        # reconstruction segment = second occurrence of c; row j predicts token j+1,
        # sampled once per paper (dataset-index seed) and shared across seeds
        rng_pos = np.random.default_rng(999_000 + pi)
        rec0 = n + len(prec)
        positions = rec0 + np.sort(rng_pos.choice(
            n - 1, size=min(args.n_positions, n - 1), replace=False))
        full = c + prec + c
        d_full = layer_dists(model, full, positions, dev)
        for s in range(args.seeds):
            rng = np.random.default_rng(1000 * pi + s)
            k = max(int(args.mask_frac * n), 1)
            mpos = rng.choice(np.arange(N_SINK, n), size=k, replace=False)
            rng_in = np.random.default_rng(500_000 + 1000 * pi + s)
            cm = list(c)
            for p, t in zip(mpos, rng_in.integers(0, tok.vocab_size, size=k)):
                cm[p] = int(t)
            d_mask = layer_dists(model, cm + prec + c, positions, dev)
            # forward KL(p_full || p_mask) per layer, mean over positions
            kl = (d_full.exp() * (d_full - d_mask)).sum(-1).mean(-1)  # (L,)
            kl_sum += kl.numpy()
            kl_cnt += 1
            print(f"[paper {pi} seed {s}] KL[-8:]="
                  + " ".join(f"{v:.3f}" for v in kl.numpy()[-8:]), flush=True)
        del d_full
        torch.cuda.empty_cache()

    sens = kl_sum / kl_cnt
    K = args.band_size
    lo = int(np.argmax([sens[i:i + K].mean() for i in range(L - K + 1)]))
    out = {"model": args.model, "n_papers": args.n_papers, "seeds": args.seeds,
           "mask_frac": args.mask_frac, "n_positions": args.n_positions,
           "sens": {"Ein_kl": sens.tolist()}, "band": [lo, lo + K - 1]}
    op = Path(__file__).resolve().parent / args.out
    op.parent.mkdir(exist_ok=True)
    op.write_text(json.dumps(out, indent=1))
    print(f"\nsens(l): " + " ".join(f"{v:.3f}" for v in sens))
    print(f"semantic band (K={K}): layers [{lo}, {lo + K - 1}]  -> {op}")


if __name__ == "__main__":
    main()
