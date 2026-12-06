#!/usr/bin/env python
"""Block I, step 2 (exploratory, after Milestone 3): which models build a massive activation on their first token?

For each of the four Milestone 3 models: the same 256 primary-fact prompts (numpy default_rng(0), without
replacement, in facts order), tokenized by pkt.models.load_tokenizer as in every earlier run, one prompt per forward
pass (no padding). At every layer (output of decoder block l, read with a forward hook as the keys are):

  ratio = residual-stream norm at position 0 / median norm of positions 1..end of the same prompt.

Per layer: median, minimum and maximum of that ratio over prompts, and the first layer where the median exceeds 10.
Also saved, because step 1 found one large key away from position 0: per prompt, the largest norm among positions
1..end over the median of positions 1..end (its median and maximum over prompts).

Output: results/m3x_first_token/<model>.csv, prompts.csv, first_token.json, first_token.md, first_token.png.
"""
from __future__ import annotations

import gc
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt.models import block_output_to_tensor, get_decoder_blocks, load_model_and_tokenizer  # noqa: E402
from pkt.run import load_yaml, start_run  # noqa: E402

LABEL = "exploratory (after Milestone 3)"
OUT, FACTS, N_PROMPTS, THRESHOLD = "results/m3x_first_token", "results/m1_facts_v2/facts.parquet", 256, 10.0


@torch.no_grad()
def token_norms(model, tok, prompt: str) -> tuple[np.ndarray, list[int]]:
    """[n_layers, T] float32 norms of every block output at every token of one unpadded prompt, and the token ids."""
    enc = tok(prompt, return_tensors="pt")
    dev = next(model.parameters()).device
    blocks = get_decoder_blocks(model)
    got: dict[int, torch.Tensor] = {}

    def make_hook(layer: int):
        def hook(module, args, output):
            got[layer] = block_output_to_tensor(output)[0].float().norm(dim=-1).cpu()
        return hook

    handles = [b.register_forward_hook(make_hook(i)) for i, b in enumerate(blocks)]
    try:
        model(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev))
    finally:
        for h in handles:
            h.remove()
    if len(got) != len(blocks):
        raise RuntimeError(f"captured {len(got)} layers, expected {len(blocks)}")
    return torch.stack([got[i] for i in range(len(blocks))]).numpy(), enc["input_ids"][0].tolist()


def figure(tables: dict[str, pd.DataFrame], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, ink2 = "#191919", "#666666"
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed categorical order, one per model
    fig, ax = plt.subplots(figsize=(7.6, 4.4), constrained_layout=True)
    for (m, t), c in zip(tables.items(), colors):
        ax.plot(t["depth"], t["ratio_median"], color=c, lw=2, marker="o", ms=3.5, label=m, zorder=3)
        ax.annotate(m, (t["depth"].iloc[-1], t["ratio_median"].iloc[-1]), xytext=(5, 0), textcoords="offset points", fontsize=8, color=ink, va="center")
    ax.axhline(THRESHOLD, color=ink2, lw=0.8, ls="--", zorder=1)
    ax.annotate("10×", (0.0, THRESHOLD), xytext=(2, 3), textcoords="offset points", fontsize=8, color=ink2)
    ax.set_yscale("log")
    ax.set_xlim(0, 1.18)
    ax.set_xlabel("relative depth, (layer + 1) / layers", fontsize=9, color=ink2)
    ax.set_ylabel("norm at position 0 / median norm of later positions\n(median over 256 prompts, log scale)", fontsize=9, color=ink2)
    ax.set_title(f"First-token residual norm by depth — {LABEL}", fontsize=10, color=ink, loc="left")
    ax.grid(True, which="major", color="#e6e6e6", lw=0.6, zorder=0)
    ax.tick_params(colors=ink2, labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cccccc")
    ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=2)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    models = load_yaml("configs/models.yaml")["milestone_3"]
    run = start_run(OUT, {"step": "m3x_first_token", "label": LABEL, "facts": FACTS, "n_prompts": N_PROMPTS, "sampling": "numpy default_rng(0).choice "
                          "over primary facts in file order, without replacement, sorted", "threshold": THRESHOLD, "models": models}, seed=0, force=True)
    facts = pd.read_parquet(FACTS)
    primary = facts[facts["primary"]].reset_index(drop=True)
    idx = np.sort(np.random.default_rng(0).choice(len(primary), size=N_PROMPTS, replace=False))
    sample = primary.iloc[idx].reset_index(drop=True)
    sample[["fact_id", "relation", "subject", "prompt"]].to_csv(run.path("prompts.csv"), index=False)
    out, tables, t0 = {}, {}, time.time()
    for entry in models:
        m = entry["short"]
        model, tok = load_model_and_tokenizer(entry["hf_id"], device="cuda", dtype=torch.bfloat16, attn_implementation=entry.get("attn_implementation"))
        n_layers = len(get_decoder_blocks(model))
        r0 = np.empty((len(sample), n_layers))      # position 0 over the median of later positions
        later = np.empty((len(sample), n_layers))   # largest later position over the median of later positions
        first_ids = []
        for i, prompt in enumerate(sample["prompt"]):
            norms, ids = token_norms(model, tok, prompt)
            if norms.shape[1] < 3:
                raise RuntimeError(f"{m}: prompt {prompt!r} has fewer than 3 tokens")
            med = np.median(norms[:, 1:], axis=1)
            r0[i], later[i] = norms[:, 0] / med, norms[:, 1:].max(axis=1) / med
            first_ids.append(ids[0])
        first_special = [i in tok.all_special_ids for i in first_ids]
        t = pd.DataFrame({"model": m, "layer": np.arange(n_layers), "depth": (np.arange(n_layers) + 1) / n_layers, "n_prompts": len(sample),
                          "ratio_median": np.median(r0, axis=0), "ratio_min": r0.min(axis=0), "ratio_max": r0.max(axis=0),
                          "later_position_max_ratio_median": np.median(later, axis=0), "later_position_max_ratio_max": later.max(axis=0)})
        t.to_csv(run.path(f"{m}.csv"), index=False)
        tables[m] = t
        above = np.flatnonzero(t["ratio_median"].to_numpy() > THRESHOLD)
        out[m] = {"hf_id": entry["hf_id"], "n_layers": n_layers, "n_prompts": int(len(sample)),
                  "first_token_is_special_in_all_prompts": bool(all(first_special)), "n_prompts_first_token_special": int(sum(first_special)),
                  "n_distinct_first_tokens": int(len(set(first_ids))), "example_first_tokens": tok.convert_ids_to_tokens(first_ids[:3]),
                  "first_layer_median_ratio_above_10": int(above[0]) if above.size else None,
                  "n_layers_median_ratio_above_10": int(above.size),
                  "max_over_layers_of_median_ratio": float(t["ratio_median"].max()), "layer_of_max_median_ratio": int(t["ratio_median"].idxmax()),
                  "max_over_layers_and_prompts_of_ratio": float(t["ratio_max"].max()),
                  "min_over_layers_of_median_ratio": float(t["ratio_median"].min()),
                  "max_over_layers_of_median_later_position_ratio": float(t["later_position_max_ratio_median"].max()),
                  "max_over_layers_and_prompts_of_later_position_ratio": float(t["later_position_max_ratio_max"].max())}
        if m == models[0]["short"]:
            run.record_runtime(model, tok, batch_size=1)
        print(f"{m}: first layer above 10x = {out[m]['first_layer_median_ratio_above_10']}, max median ratio {out[m]['max_over_layers_of_median_ratio']:.1f} "
              f"(layer {out[m]['layer_of_max_median_ratio']})  {time.time() - t0:.0f}s", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    run.write_json("first_token.json", {"label": LABEL, "per_model": out})
    figure(tables, run.path("first_token.png"))
    L = [f"# First-token activations — {LABEL}", "",
         f"{N_PROMPTS} primary-fact prompts, the same for all four models; ratio = norm at position 0 over the median norm of positions 1..end, per prompt and layer.", "",
         "| model | first token | layers | first layer with median ratio > 10 | layers with median ratio > 10 | largest median ratio (layer) | smallest median ratio | "
         "largest ratio over prompts and layers | later positions: largest median / largest single ratio |", "|---|---|---|---|---|---|---|---|---|"]
    for m, r in out.items():
        ft = "start token" if r["first_token_is_special_in_all_prompts"] else "text"
        L.append(f"| {m} | {ft} (e.g. `{' '.join(r['example_first_tokens'])}`) | {r['n_layers']} | "
                 f"{'–' if r['first_layer_median_ratio_above_10'] is None else r['first_layer_median_ratio_above_10']} | {r['n_layers_median_ratio_above_10']} | "
                 f"{r['max_over_layers_of_median_ratio']:.1f} ({r['layer_of_max_median_ratio']}) | {r['min_over_layers_of_median_ratio']:.2f} | "
                 f"{r['max_over_layers_and_prompts_of_ratio']:.1f} | {r['max_over_layers_of_median_later_position_ratio']:.1f} / "
                 f"{r['max_over_layers_and_prompts_of_later_position_ratio']:.1f} |")
    with open(run.path("first_token.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    run.finish({"label": LABEL, "seconds": round(time.time() - t0, 1), "per_model": {m: r["first_layer_median_ratio_above_10"] for m, r in out.items()}})
    print("\n".join(L))
