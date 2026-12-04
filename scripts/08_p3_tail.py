#!/usr/bin/env python
"""Step 8 (P3): probe-restricted versus PCA-restricted swaps at the pair's validation-selected cell, on test.

The mapped test key (step-04 Procrustes map) keeps only its top-k components in (a) the recipient's PCA basis
(principal components of the recipient's training keys of the pair at ℓB) or (b) the recipient's probe basis
(top-k right singular vectors of the recipient's answer-probe weights at ℓB; probe as in step 07); all other
components are set to the recipient's training mean μ_B. k ∈ {8, 16, 32, 64, 128, 256}. Reports accuracy with
bootstrap CIs and the share of the recipient's training variance captured by each basis.

Outputs in <out_root>/<donor>__to__<recipient>/: p3_curves.parquet, p3_outcomes.parquet, summary.json. GPU.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.evaluate import load_pair, run_swap  # noqa: E402
from pkt.maps import restrict_to_subspace, subspace_variance_share  # noqa: E402
from pkt.metrics import KeyStats  # noqa: E402
from pkt.models import load_model_and_tokenizer  # noqa: E402
from pkt.pipeline import ModelProbeData, fit_map, load_sweep, pair_splits, pairings, sweep_completion  # noqa: E402
from pkt.probes import probe_rank, probe_right_basis  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402
from pkt.stats import bootstrap_ci  # noqa: E402

KS = (8, 16, 32, 64, 128, 256)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--unembed-run", required=True)
    ap.add_argument("--unembed-cache", default="cache/unembed")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--label", choices=("confirmatory", "exploratory"), default=None,
                    help="override the config's label (Milestone 2: exploratory if Gate 1b failed)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    if args.label is not None:
        cfg["label"] = args.label
    seed, cap, bs, mnt = int(cfg["seed"]), int(cfg["train_cap"]), int(cfg["batch_size"]), int(cfg["max_new_tokens"])
    name = f"{args.donor}__to__{args.recipient}"
    sweep = load_sweep(os.path.join(cfg["out_root"], name))
    method = sweep["summary"].get("procrustes_method", "reference")
    cseed = sweep_completion(sweep, args.device)  # same completion and device as step 04 (DEVIATIONS.md 2026-12-03)
    lA, lB = sweep["selected"]["layer_A"], sweep["selected"]["layer_B"]
    run = start_run(os.path.join(args.out_root, name), {**cfg, "step": "08_p3_tail", "donor": args.donor,
                    "recipient": args.recipient, "ks": list(KS), "layer_A": lA, "layer_B": lB,
                    "procrustes_method": method, "completion_seed_used": cseed,
                    "map_device": args.device if method == "span" else "cpu"}, seed=seed, force=args.force)
    t0 = time.time()
    facts_path = os.path.join(cfg["facts_run"], "facts.parquet")
    pair = load_pair(cfg["cache_root"], args.donor, args.recipient, facts_path)
    train, val, test = pair_splits(pair, cap, seed)
    _, test_pairs = pairings(val, test, seed)
    test_d = [d for d, _ in test_pairs]
    K_B_train = pair.keys("B", train, lB)
    m = fit_map(pair.keys("A", train, lA), K_B_train, method, args.device if method == "span" else None, cseed)
    mapped = m.apply(pair.keys("A", test, lA)[test_d])
    pcs = KeyStats.fit(K_B_train).pcs
    rec = ModelProbeData(cfg["cache_root"], args.recipient, facts_path, args.unembed_cache, args.unembed_run, cap, seed)
    probe, _, probe_val_acc = rec.fit(lB)
    rank = probe_rank(probe)  # <= distinct training answers − 1; probe-basis k above it is undefined (NaN)
    bases = {"pca": lambda k: pcs[:k], "probe": lambda k: probe_right_basis(probe, k) if k <= rank else None}
    t_prep = time.time() - t0

    entry = resolve_model("configs/models.yaml", args.recipient)
    model, tok = load_model_and_tokenizer(entry["hf_id"], device=args.device, attn_implementation=entry.get("attn_implementation"))
    t1 = time.time()
    curves, outcomes = [], []
    for basis, get in bases.items():
        for k in KS:
            B = get(k)
            if B is None:
                curves.append({"basis": basis, "k": k, "acc": float("nan"), "lo": float("nan"), "hi": float("nan"),
                               "n": 0, "variance_share": float("nan")})
                print(f"  {basis:5s} k={k:3d}: undefined (probe rank {rank})", flush=True)
                continue
            res = run_swap(model, tok, test, test_pairs, restrict_to_subspace(mapped, m.mu_B, B), layer_B=lB,
                           batch_size=bs, max_new_tokens=mnt)
            ci = bootstrap_ci(res["successes"], n_boot=int(cfg["n_boot"]), seed=seed)
            curves.append({"basis": basis, "k": k, "acc": ci["mean"], "lo": ci["lo"], "hi": ci["hi"], "n": ci["n"],
                           "variance_share": subspace_variance_share(K_B_train, B)})
            outcomes.append(pd.DataFrame({"basis": basis, "k": k, "pair_idx": range(res["n"]), "success": res["successes"]}))
            print(f"  {basis:5s} k={k:3d}: {ci['mean']:.3f} [{ci['lo']:.3f}, {ci['hi']:.3f}]  "
                  f"variance share {curves[-1]['variance_share']:.3f}", flush=True)
    t_swaps = time.time() - t1
    cur = pd.DataFrame(curves)
    cur.to_parquet(run.path("p3_curves.parquet"), index=False)
    pd.concat(outcomes).to_parquet(run.path("p3_outcomes.parquet"), index=False)
    piv = cur.pivot(index="k", columns="basis", values="acc")
    diff = (piv["probe"] - piv["pca"]).to_dict()
    summary = {"donor": args.donor, "recipient": args.recipient, "label": cfg.get("label", "confirmatory"),
               "layer_A": lA, "layer_B": lB, "unrestricted_test": sweep["selected"]["test"]["mean"],
               "probe_val_acc_recipient": probe_val_acc, "probe_alpha": probe.alpha, "probe_rank": rank,
               "probe_minus_pca": {int(k): float(v) for k, v in diff.items()},
               "probe_ge_pca_plus_5_all_k_le_64": bool(all(diff[k] >= 0.05 for k in KS if k <= 64)),  # NaN fails
               "seconds_prep": round(t_prep, 1), "seconds_swaps": round(t_swaps, 1), "n_swaps": len(curves)}
    run.finish(summary)
    print(f"{name}: probe − PCA by k {summary['probe_minus_pca']}; {t_swaps:.0f}s of swaps")


if __name__ == "__main__":
    main()
