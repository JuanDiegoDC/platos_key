#!/usr/bin/env python
"""Toy transformers for the read-late / write-early question. EXPLORATORY (after Milestone 2), Block F step 3.

Question: does "read late, write early" appear in small transformers trained from scratch, and does the best write
layer sit where the final position stops reading the subject?

Data. 2,000 subjects, each named by a unique ordered pair of tokens from a pool of 200 name pieces; 4 relations,
each with 50 answers assigned at random per subject. Prompt [BOS, name1, name2, relation]; target = the answer
token (relation r has its own 50 answer tokens). Models train on all 8,000 facts. Subjects are split 60/20/20
(map fitting / validation / test) for the swap analyses.

Models. Causal pre-LN transformers, 8 layers, 4 heads, widths 128 (A) and 96 (B), learned positions, GELU MLP
(4x), AdamW, trained until every fact is answered correctly (at least 99% required; the run fails otherwise).
Three seeds for the pair; data and splits are redrawn per seed.

Analyses, per seed (layer ℓ = output of block ℓ, depth (ℓ + 1)/8; the key is the residual stream at name2):
  c. per model and layer: ridge probe from the key to each relation's answer (one-hot, fit on map-fitting
     subjects, λ chosen and scored on validation subjects, mean over the 4 relations); accuracy on validation
     facts with attention from the relation position to name2 blocked from that layer upward.
  d. swap grids as in Milestone 2: Procrustes rotation plus one global scale fitted on map-fitting subjects
     (n = 1,200 > d, so the rotation is unique); the donor's mapped key for subject s is written at name2 of the
     recipient's prompt for s' (same relation and split, different answer); success = the recipient outputs s's
     answer. Every layer pair, A→B and B→A; within-model grids with identity plus scale; random-rotation (5 seeds)
     and shuffled-correspondence controls at the selected cell on test; validation surfaces, test at the selected
     cell; Registration 2 peaks (cells ≥ 90% of the maximum) and Δ = donor peak depth − recipient peak depth;
     mutual kNN surface (k = 10, cosine, validation subjects) and its peak.
  e. checks: Δ > 0 in both directions; best write layer at or before the reading-finished layer (lowest ℓ for
     which blocking from ℓ upward keeps ≥ 90% of normal accuracy); best read layer at or after the completion
     layer (first layer whose probe accuracy reaches 90% of its maximum).

Outputs in results/m2x/toy/: results.csv (every cell, every seed, probe and knockout curves), summary.json,
config.yaml, meta.json; report.md and surfaces.png are made from these by scripts/m2x_toy_report.py. Stops with exit code 3 if a random-rotation control reaches 3%.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.m2x import first_layer_reaching, fit_scale_map, reading_finished_layer  # noqa: E402
from pkt.maps import LinearMap, fit_procrustes, random_rotation_map  # noqa: E402
from pkt.metrics import mutual_knn  # noqa: E402
from pkt.run import start_run  # noqa: E402
from pkt.surfaces import p5_delta, peak_centroid  # noqa: E402

N_SUBJECTS, N_PIECES, N_REL, N_ANS, N_LAYERS, N_HEADS = 2000, 200, 4, 50, 8, 4
WIDTHS = {"A": 128, "B": 96}
BOS = 0
VOCAB = 1 + N_PIECES + N_REL + N_REL * N_ANS
POS_NAME2, POS_REL = 2, 3
LABEL = "exploratory (after Milestone 2)"


# ---- data -------------------------------------------------------------------------------------------


def make_data(seed: int) -> dict:
    """Subjects (unique ordered pairs of name pieces), answers [n_subjects, n_rel], and the subject split."""
    rng = np.random.default_rng(seed)
    codes = rng.choice(N_PIECES * N_PIECES, size=N_SUBJECTS, replace=False)  # unique ordered pairs
    names = np.stack([codes // N_PIECES, codes % N_PIECES], axis=1)
    answers = rng.integers(0, N_ANS, size=(N_SUBJECTS, N_REL))
    perm = rng.permutation(N_SUBJECTS)
    n_fit, n_val = int(0.6 * N_SUBJECTS), int(0.2 * N_SUBJECTS)
    split = {"fit": np.sort(perm[:n_fit]), "val": np.sort(perm[n_fit:n_fit + n_val]), "test": np.sort(perm[n_fit + n_val:])}
    return {"names": names, "answers": answers, "split": split}


def prompts(names: np.ndarray, subjects: np.ndarray, relations: np.ndarray) -> torch.Tensor:
    """[BOS, name1, name2, relation] token ids for (subject, relation) pairs."""
    ids = np.stack([np.full(len(subjects), BOS), 1 + names[subjects, 0], 1 + names[subjects, 1],
                    1 + N_PIECES + relations], axis=1)
    return torch.from_numpy(ids).long()


def answer_tokens(answers: np.ndarray, subjects: np.ndarray, relations: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(1 + N_PIECES + N_REL + relations * N_ANS + answers[subjects, relations]).long()


def make_pairing(answers: np.ndarray, subjects: np.ndarray, seed: int) -> pd.DataFrame:
    """For every donor fact (s, r) with s in `subjects`: a recipient subject s' of the same split with a different
    answer for r, drawn with a seeded generator (the Milestone 2 pairing rule)."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(N_REL):
        for s in subjects:
            cand = subjects[answers[subjects, r] != answers[s, r]]
            rows.append((int(s), r, int(rng.choice(cand))))
    return pd.DataFrame(rows, columns=["donor", "relation", "recipient"])


# ---- model ------------------------------------------------------------------------------------------


class Block(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n_heads = n_heads

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, T, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_heads, d // self.n_heads).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / math.sqrt(d // self.n_heads) + mask  # mask: additive [T, T]
        x = x + self.proj((att.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, T, d))
        return x + self.mlp(self.ln2(x))


class ToyTransformer(nn.Module):
    """Causal pre-LN transformer. forward() returns the logits at the last position and, per block, the residual
    stream at name2 after that block (the keys)."""

    def __init__(self, d: int):
        super().__init__()
        self.tok, self.pos = nn.Embedding(VOCAB, d), nn.Embedding(4, d)
        self.blocks = nn.ModuleList([Block(d, N_HEADS) for _ in range(N_LAYERS)])
        self.ln_f, self.head = nn.LayerNorm(d), nn.Linear(d, VOCAB)

    def forward(self, ids: torch.Tensor, patch: tuple[int, torch.Tensor] | None = None, block_from: int | None = None,
                block_pos: int = POS_NAME2):
        """patch = (layer, values [B, d]): overwrite the output of block `layer` at name2 (the swap).
        block_from = ℓ: the relation position cannot attend to block_pos (name2 unless stated) in blocks ℓ, ℓ+1, ...
        (the knockout)."""
        T = ids.shape[1]
        x = self.tok(ids) + self.pos(torch.arange(T, device=ids.device))
        causal = torch.full((T, T), float("-inf"), device=ids.device).triu(1)
        blocked = causal.clone()
        blocked[POS_REL, block_pos] = float("-inf")
        keys = []
        for l, blk in enumerate(self.blocks):
            x = blk(x, blocked if block_from is not None and l >= block_from else causal)
            if patch is not None and patch[0] == l:
                x = x.clone()
                x[:, POS_NAME2] = patch[1].to(x.dtype)
            keys.append(x[:, POS_NAME2])
        return self.head(self.ln_f(x[:, -1])), torch.stack(keys, dim=1)


def train_model(d: int, data: dict, seed: int, device: str, max_steps: int = 40000) -> tuple[ToyTransformer, dict]:
    """AdamW on all facts until every fact is correct (checked every 250 steps) or max_steps."""
    torch.manual_seed(seed)
    model = ToyTransformer(d).to(device)
    subj, rel = np.repeat(np.arange(N_SUBJECTS), N_REL), np.tile(np.arange(N_REL), N_SUBJECTS)
    X, Y = prompts(data["names"], subj, rel).to(device), answer_tokens(data["answers"], subj, rel).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=max_steps, pct_start=0.05)
    gen = torch.Generator(device=device).manual_seed(seed)
    acc, step = 0.0, 0
    for step in range(1, max_steps + 1):
        idx = torch.randint(0, len(X), (1024,), device=device, generator=gen)
        loss = F.cross_entropy(model(X[idx])[0], Y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 250 == 0:
            with torch.no_grad():
                acc = float((model(X)[0].argmax(-1) == Y).float().mean())
            if acc == 1.0:
                break
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if acc < 0.99:
        raise RuntimeError(f"width {d}, seed {seed}: accuracy {acc:.4f} after {step} steps is below 99%")
    return model, {"steps": step, "train_acc": acc, "final_loss": float(loss.detach())}


# ---- analyses -----------------------------------------------------------------------------------------


@torch.no_grad()
def subject_keys(model: ToyTransformer, data: dict, device: str) -> np.ndarray:
    """Keys [n_subjects, n_layers, d] (float64). The key at name2 does not depend on the relation (causal mask)."""
    subj = np.arange(N_SUBJECTS)
    return model(prompts(data["names"], subj, np.zeros(N_SUBJECTS, dtype=int)).to(device))[1].double().cpu().numpy()


def probe_curve(keys: np.ndarray, data: dict) -> list[float]:
    """Per layer: ridge regression from the key to the one-hot answer of each relation, fitted on map-fitting
    subjects; λ from a fixed grid chosen by validation accuracy; mean validation top-1 accuracy over relations."""
    fit, val = data["split"]["fit"], data["split"]["val"]
    out = []
    for l in range(N_LAYERS):
        Xf, Xv = keys[fit, l], keys[val, l]
        mu = Xf.mean(axis=0)
        Xf, Xv = Xf - mu, Xv - mu
        G = Xf.T @ Xf
        best = 0.0
        for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
            Ainv = np.linalg.inv(G + lam * np.trace(G) / G.shape[0] * np.eye(G.shape[0]))
            accs = []
            for r in range(N_REL):
                Yf = np.eye(N_ANS)[data["answers"][fit, r]]
                W = Ainv @ Xf.T @ (Yf - Yf.mean(axis=0))
                accs.append(float(((Xv @ W + Yf.mean(axis=0)).argmax(axis=1) == data["answers"][val, r]).mean()))
            best = max(best, float(np.mean(accs)))
        out.append(best)
    return out


@torch.no_grad()
def knockout_curve(model: ToyTransformer, data: dict, device: str) -> tuple[float, list[float], float]:
    """(normal accuracy, accuracy with relation→name2 attention blocked from layer ℓ upward, accuracy with
    relation→name1 attention blocked at every layer) on validation facts. The last number is a diagnostic that is
    not in the Block F list: it says how much the final position relies on reading name1 directly instead of
    through the state at name2, which bounds what a swap at name2 alone can do."""
    val = data["split"]["val"]
    subj, rel = np.repeat(val, N_REL), np.tile(np.arange(N_REL), len(val))
    X, Y = prompts(data["names"], subj, rel).to(device), answer_tokens(data["answers"], subj, rel).to(device)
    acc = lambda bf: float((model(X, block_from=bf)[0].argmax(-1) == Y).float().mean())  # noqa: E731
    name1_blocked = float((model(X, block_from=0, block_pos=1)[0].argmax(-1) == Y).float().mean())
    return acc(None), [acc(l) for l in range(N_LAYERS)], name1_blocked


@torch.no_grad()
def swap_outcomes(recipient: ToyTransformer, data: dict, pairing: pd.DataFrame, values: np.ndarray, layer: int, device: str) -> np.ndarray:
    """Write values[i] at name2, block `layer`, of the recipient's prompt for (pairing.recipient[i], relation[i]);
    success = the recipient outputs the donor's answer."""
    rel = pairing["relation"].to_numpy()
    X = prompts(data["names"], pairing["recipient"].to_numpy(), rel).to(device)
    target = answer_tokens(data["answers"], pairing["donor"].to_numpy(), rel).to(device)
    logits, _ = recipient(X, patch=(layer, torch.from_numpy(values).float().to(device)))
    return (logits.argmax(-1) == target).cpu().numpy()


def swap_grid(donor_keys, recipient_keys, recipient, data, pairing, device, within: bool):
    """Validation outcomes for every (donor layer, recipient layer). Returns long per-fact outcomes and the maps."""
    fit = data["split"]["fit"]
    d_idx = pairing["donor"].to_numpy()
    frames, maps = [], {}
    for lA in range(N_LAYERS):
        for lB in range(N_LAYERS):
            m = (fit_scale_map(donor_keys[fit, lA], recipient_keys[fit, lB]) if within
                 else fit_procrustes(donor_keys[fit, lA], recipient_keys[fit, lB], method="reference"))
            maps[(lA, lB)] = m
            ok = swap_outcomes(recipient, data, pairing, m.apply(donor_keys[d_idx, lA]), lB, device)
            frames.append(pd.DataFrame({"layer_A": lA, "layer_B": lB, "pair_idx": np.arange(len(ok)), "success": ok}))
    return pd.concat(frames, ignore_index=True), maps


def analyse_direction(name, donor_keys, recipient_keys, recipient, data, device, seed, within) -> tuple[dict, pd.DataFrame]:
    val_pairing = make_pairing(data["answers"], data["split"]["val"], seed)
    test_pairing = make_pairing(data["answers"], data["split"]["test"], seed)
    outcomes, maps = swap_grid(donor_keys, recipient_keys, recipient, data, val_pairing, device, within)
    surf = outcomes.groupby(["layer_A", "layer_B"], as_index=False)["success"].mean().rename(columns={"success": "value"})
    best = surf.sort_values(["layer_A", "layer_B"]).loc[lambda g: g["value"] == g["value"].max()].iloc[0]
    lA, lB = int(best["layer_A"]), int(best["layer_B"])
    m = maps[(lA, lB)]
    K_test = donor_keys[test_pairing["donor"].to_numpy(), lA]
    test_acc = float(swap_outcomes(recipient, data, test_pairing, m.apply(K_test), lB, device).mean())
    res = {"direction": name, "within": within, "selected": {"layer_A": lA, "layer_B": lB, "val": float(best["value"]), "test": test_acc},
           "n_val": len(val_pairing), "n_test": len(test_pairing),
           "peak": peak_centroid(surf, N_LAYERS, N_LAYERS), "delta": p5_delta(outcomes, N_LAYERS, N_LAYERS, n_boot=1000, seed=0)}
    if not within:
        fit = data["split"]["fit"]
        rand = [float(swap_outcomes(recipient, data, test_pairing, random_rotation_map(m, seed=s).apply(K_test), lB, device).mean())
                for s in range(5)]
        perm = np.random.default_rng(0).permutation(len(fit))
        m_shuf = fit_procrustes(donor_keys[fit, lA][perm], recipient_keys[fit, lB], method="reference")
        mean_map = LinearMap(mu_A=m.mu_A, mu_B=m.mu_B, W=np.zeros_like(m.W), s=0.0)
        res["controls"] = {"random_rotation": rand, "random_rotation_max": max(rand),
                           "shuffled": float(swap_outcomes(recipient, data, test_pairing, m_shuf.apply(K_test), lB, device).mean()),
                           "recipient_mean": float(swap_outcomes(recipient, data, test_pairing, mean_map.apply(K_test), lB, device).mean())}
        val = data["split"]["val"]
        mk = pd.DataFrame([{"layer_A": a, "layer_B": b, "value": mutual_knn(donor_keys[val, a], recipient_keys[val, b], k=10)}
                           for a in range(N_LAYERS) for b in range(N_LAYERS)])
        res["mknn_peak"] = peak_centroid(mk, N_LAYERS, N_LAYERS)
        top = mk.sort_values(["layer_A", "layer_B"]).loc[lambda g: g["value"] == g["value"].max()].iloc[0]
        res["mknn_argmax"] = {"layer_A": int(top["layer_A"]), "layer_B": int(top["layer_B"]), "value": float(top["value"])}
        surf = surf.merge(mk.rename(columns={"value": "mknn"}), on=["layer_A", "layer_B"])
    return res, surf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/m2x/toy")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-steps", type=int, default=40000)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = {"step": "toy/transformer_toy.py", "label": LABEL, "seeds": args.seeds, "n_subjects": N_SUBJECTS, "n_pieces": N_PIECES,
           "n_relations": N_REL, "n_answers": N_ANS, "n_layers": N_LAYERS, "n_heads": N_HEADS, "widths": WIDTHS,
           "optimizer": "AdamW lr 1e-3 (one-cycle), weight decay 0.01, batch 1024", "max_steps": args.max_steps, "device": args.device}
    run = start_run(args.out, cfg, seed=args.seeds[0], force=args.force)
    t0 = time.time()
    rows, per_seed, stop = [], {}, None
    for seed in args.seeds:
        data = make_data(seed)
        models, train_info, keys, probe, knock, normal, name1_blocked = {}, {}, {}, {}, {}, {}, {}
        for i, (name, d) in enumerate(WIDTHS.items()):
            models[name], train_info[name] = train_model(d, data, seed=1000 * seed + i, device=args.device, max_steps=args.max_steps)
            keys[name] = subject_keys(models[name], data, args.device)
            probe[name] = probe_curve(keys[name], data)
            normal[name], knock[name], name1_blocked[name] = knockout_curve(models[name], data, args.device)
            for l in range(N_LAYERS):
                rows.append({"seed": seed, "kind": "probe", "donor": name, "recipient": "", "layer_A": l, "layer_B": -1, "value": probe[name][l]})
                rows.append({"seed": seed, "kind": "knockout", "donor": "", "recipient": name, "layer_A": -1, "layer_B": l, "value": knock[name][l]})
            print(f"seed {seed} model {name} (d={d}): {train_info[name]}  normal val acc {normal[name]:.3f}  {time.time() - t0:.0f}s", flush=True)
            print(f"   probe {np.round(probe[name], 3).tolist()}\n   knockout {np.round(knock[name], 3).tolist()}"
                  f"\n   relation→name1 blocked at every layer: {name1_blocked[name]:.3f}", flush=True)
        layers = list(range(N_LAYERS))
        completion = {n: first_layer_reaching(layers, probe[n]) for n in WIDTHS}
        reading = {n: reading_finished_layer(layers, knock[n], normal[n]) for n in WIDTHS}
        directions = {}
        for dn, rn in (("A", "B"), ("B", "A"), ("A", "A"), ("B", "B")):
            res, surf = analyse_direction(f"{dn}→{rn}", keys[dn], keys[rn], models[rn], data, args.device, seed, within=dn == rn)
            directions[f"{dn}->{rn}"] = res
            for r in surf.to_dict("records"):
                rows.append({"seed": seed, "kind": "transfer_val", "donor": dn, "recipient": rn, "layer_A": int(r["layer_A"]),
                             "layer_B": int(r["layer_B"]), "value": r["value"]})
                if "mknn" in r:
                    rows.append({"seed": seed, "kind": "mknn_val", "donor": dn, "recipient": rn, "layer_A": int(r["layer_A"]),
                                 "layer_B": int(r["layer_B"]), "value": r["mknn"]})
            print(f"seed {seed} {dn}→{rn}: selected {res['selected']}  peak ({res['peak']['depth_A']:.2f}, {res['peak']['depth_B']:.2f})"
                  f"  Δ {res['delta']['delta']:+.3f} [{res['delta']['lo']:+.3f}, {res['delta']['hi']:+.3f}]  {res.get('controls', '')}", flush=True)
            if "controls" in res and res["controls"]["random_rotation_max"] >= 0.03:
                stop = f"seed {seed} {dn}→{rn}: random-rotation control reaches {res['controls']['random_rotation_max']:.1%}"
        checks = {}
        for dn, rn in (("A", "B"), ("B", "A")):
            sel = directions[f"{dn}->{rn}"]["selected"]
            checks[f"{dn}->{rn}"] = {
                "delta_gt_0": bool(directions[f"{dn}->{rn}"]["delta"]["delta"] > 0),
                "best_write_layer": sel["layer_B"], "reading_finished_layer_recipient": reading[rn],
                "write_at_or_before_reading_finished": (None if reading[rn] is None else bool(sel["layer_B"] <= reading[rn])),
                "best_read_layer": sel["layer_A"], "completion_layer_donor": completion[dn],
                "read_at_or_after_completion": bool(sel["layer_A"] >= completion[dn])}
        per_seed[str(seed)] = {"train": train_info, "normal_val_acc": normal, "probe": probe, "knockout": knock,
                               "acc_name1_blocked_all_layers": name1_blocked, "chance": 1.0 / N_ANS,
                               "completion_layer": completion, "reading_finished_layer": reading,
                               "directions": directions, "checks": checks}
        if stop:
            break
    pd.DataFrame(rows).to_csv(run.path("results.csv"), index=False)
    run.finish({"label": LABEL, "per_seed": per_seed, "STOP": stop, "seconds": round(time.time() - t0, 1)})
    if stop:
        print("STOP:", stop)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
