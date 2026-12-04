#!/usr/bin/env python
"""Step 9 (P4): rescaled ridge versus rotation at the pair's validation-selected cell, and spectral mismatch.

Rescaled ridge (pkt.maps.fit_ridge, predictions rescaled to ‖Z_B‖_F) with λ = α · ‖Z_A‖_F² / n_train,
α ∈ {1e-3, 1e-2, 1e-1, 1, 10} chosen on validation transfer (ties: smallest α), then scored on test. Rotation
accuracy is step 04's test transfer at the same cell. Spectral mismatch: mean |difference| of the donor's and the
recipient's cumulative explained-variance curves (pair training keys at ℓA and ℓB) over components
1 … min(d_A, d_B, n_train − 1). Covariance spectra of both models at every grid layer are saved (descriptive).

Outputs in <out_root>/<donor>__to__<recipient>/: ridge_alpha.parquet, spectra.parquet, test_outcomes_ridge.parquet,
summary.json. GPU.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.evaluate import load_pair, run_swap  # noqa: E402
from pkt.maps import fit_ridge  # noqa: E402
from pkt.metrics import KeyStats, spectral_mismatch  # noqa: E402
from pkt.models import load_model_and_tokenizer  # noqa: E402
from pkt.pipeline import load_sweep, pair_splits, pairings  # noqa: E402
from pkt.run import load_yaml, resolve_model, start_run  # noqa: E402
from pkt.stats import bootstrap_ci  # noqa: E402

ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--donor", required=True)
    ap.add_argument("--recipient", required=True)
    ap.add_argument("--out-root", required=True)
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
    lA, lB = sweep["selected"]["layer_A"], sweep["selected"]["layer_B"]
    run = start_run(os.path.join(args.out_root, name), {**cfg, "step": "09_p4_rotation", "donor": args.donor,
                    "recipient": args.recipient, "alphas": list(ALPHAS), "layer_A": lA, "layer_B": lB},
                    seed=seed, force=args.force)
    t0 = time.time()
    pair = load_pair(cfg["cache_root"], args.donor, args.recipient, os.path.join(cfg["facts_run"], "facts.parquet"))
    train, val, test = pair_splits(pair, cap, seed)
    val_pairs, test_pairs = pairings(val, test, seed)
    val_d, test_d = [d for d, _ in val_pairs], [d for d, _ in test_pairs]

    # ---- spectra at every grid layer (pair training keys) and mismatch at the selected cell ------------------
    grid = sweep["grid"]
    spec_rows, ev = [], {}
    for side, model, layers in (("A", args.donor, sorted(grid.layer_A.unique())), ("B", args.recipient, sorted(grid.layer_B.unique()))):
        for l in layers:
            e = KeyStats.fit(pair.keys(side, train, l)).eigenvalues
            ev[(side, l)] = e
            spec_rows.append(pd.DataFrame({"model": model, "role": side, "layer": l, "component": np.arange(1, e.size + 1), "eigenvalue": e}))
    pd.concat(spec_rows).to_parquet(run.path("spectra.parquet"), index=False)
    n_comp = min(pair.d_A, pair.d_B, len(train) - 1)
    mismatch = spectral_mismatch(ev[("A", lA)], ev[("B", lB)], n_comp)
    t_spec = time.time() - t0

    # ---- rescaled ridge: α on validation transfer, then test ----------------------------------------------
    entry = resolve_model("configs/models.yaml", args.recipient)
    model, tok = load_model_and_tokenizer(entry["hf_id"], device=args.device, attn_implementation=entry.get("attn_implementation"))
    t1 = time.time()
    K_A, K_B = pair.keys("A", train, lA), pair.keys("B", train, lB)
    scale = float(np.linalg.norm(K_A - K_A.mean(0)) ** 2 / len(train))
    rows, maps = [], {}
    for a in ALPHAS:
        maps[a] = fit_ridge(K_A, K_B, lam=a * scale, rescale=True)
        r = run_swap(model, tok, val, val_pairs, maps[a].apply(pair.keys("A", val, lA)[val_d]), layer_B=lB, batch_size=bs, max_new_tokens=mnt)
        rows.append({"alpha": a, "lambda": a * scale, "val_acc": r["acc"], "s": maps[a].s})
        print(f"  ridge α={a:g}: val {r['acc']:.3f}", flush=True)
    tab = pd.DataFrame(rows)
    tab.to_parquet(run.path("ridge_alpha.parquet"), index=False)
    best = float(tab.loc[tab["val_acc"].idxmax(), "alpha"])
    r = run_swap(model, tok, test, test_pairs, maps[best].apply(pair.keys("A", test, lA)[test_d]), layer_B=lB, batch_size=bs, max_new_tokens=mnt)
    pd.DataFrame({"success": r["successes"]}).to_parquet(run.path("test_outcomes_ridge.parquet"), index=False)
    t_ridge = time.time() - t1
    ridge_ci = bootstrap_ci(r["successes"], n_boot=int(cfg["n_boot"]), seed=seed)
    rot = float(sweep["selected"]["test"]["mean"])
    summary = {"donor": args.donor, "recipient": args.recipient, "label": cfg.get("label", "confirmatory"),
               "layer_A": lA, "layer_B": lB, "ridge_alpha": best, "ridge_test": ridge_ci, "rotation_test": rot,
               "ridge_minus_rotation": ridge_ci["mean"] - rot, "spectral_mismatch": mismatch, "n_components": n_comp,
               "seconds_spectra": round(t_spec, 1), "seconds_ridge": round(t_ridge, 1), "n_swaps": len(ALPHAS) + 1}
    run.finish(summary)
    print(f"{name}: ridge {ridge_ci['mean']:.3f} (α={best:g}) vs rotation {rot:.3f}; spectral mismatch {mismatch:.4f}")


if __name__ == "__main__":
    main()
