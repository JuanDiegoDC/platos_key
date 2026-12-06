#!/usr/bin/env python
"""Milestone 3 (Registration 3): the full report, from saved runs only -> notes/m3_report.md (and stdout).
Every number is read from results/m3_*/; nothing is computed here beyond sums, medians and formatting."""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from pkt import m3  # noqa: E402

A, F = (os.path.join("results/m3_sweep", m3.MAP_DIRS[v]) for v in ("A", "F"))
CAP_HOURS = 10.0


def rj(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def gpu_times(path: str = "results/m3_logs/gpu_time.log") -> list[tuple[str, int, int]]:
    out = []
    for line in open(path, encoding="utf-8"):
        m = re.match(r"END (\S+) rc=(\d+) seconds=(\d+)", line)
        if m:
            out.append((m.group(1), int(m.group(2)), int(m.group(3))))
    return out


def main() -> None:
    names, models = m3.milestone3_pair_names(), m3.milestone3_models()
    start = rj("results/m3_start_tokens/start_tokens.json")
    p0 = rj("results/m3_position0/position0.json")
    counts = rj("results/m3_recall/pair_counts.json")
    gate = rj("results/m3_gate1c/gate1c.json")
    dec = rj("results/m3_decisions/decisions.json")
    tmpl = rj("results/m3_template/template.json")
    insample = rj("results/m3_template/in_sample.json")
    SA = {p: rj(os.path.join(A, p, "summary.json")) for p in names}
    SF = {p: rj(os.path.join(F, p, "summary.json")) for p in names}
    CA = {p: rj(os.path.join(A, p, "controls.json")) for p in names}
    MA = {p: rj(os.path.join(A, p, "meta.json")) for p in names}
    inc = gate["included"]["included"]
    lab = gate["label_for_H1_H5"]
    L = [f"# Milestone 3 report (Block H) — {lab}", "",
         "Registration 3: https://osf.io/d37us (text `PREREGISTRATION_3.md`, commit c654c01), filed 6 December 2026 before any Milestone 3 computation. "
         "Models: meta-llama/Llama-3.1-8B, allenai/OLMo-2-1124-7B, deepseek-ai/deepseek-llm-7b-base, Qwen/Qwen3-8B-Base; 12 directed pairs. "
         "Every number below is read from a saved run under `results/m3_*/`.", ""]

    L += ["## 1. Template, start tokens, position-0 facts", "",
          f"- Template T sha256 `{tmpl['T_sha256_le_float64_c_order']}` (`results/m3_template/`, frozen and pushed before any Milestone 3 tokenizer or model was loaded). "
          f"In-sample check on the 12 Milestone 2 surfaces: Spearman ρ median {insample['median']:.3f} (range {insample['min']:.3f} to {insample['max']:.3f}).",
          "- Identity-patch check: " + "; ".join(f"{m} {'passes' if rj(f'results/m3_identity/{m}/summary.json')['pass'] else 'FAILS'} with "
                                                  f"{rj(f'results/m3_identity/{m}/summary.json')['attention_to_use']} attention" for m in models) + ".", "",
          "| model | adds a start token (tokenizer output) | Registration 3 expected | recalled primary facts | position-0 facts: train / val / test | affected (H5) |",
          "|---|---|---|---|---|---|"]
    expected = {"llama-3.1-8b": "yes", "olmo-2-7b": "no", "deepseek-7b": "yes", "qwen3-8b": "no"}
    for m in models:
        r, b = p0["per_model"][m], p0["per_model"][m]["by_split"]
        got = "yes" if start[m]["adds_start_token"] else "no"
        L.append(f"| {start[m]['hf_id']} | {got} | {expected[m]}{'' if got == expected[m] else ' (**differs**)'} | {r['n_recalled_primary']} | "
                 f"{b['train']['n_position_0']} / {b['val']['n_position_0']} / {b['test']['n_position_0']} | {'yes' if m in p0['affected_models'] else 'no'} |")

    L += ["", "## 2. Recall and pair counts (primary facts)", "", f"Primary facts: {counts['n_facts']}.", "",
          "| model | recalled | recall % | train | val | test |", "|---|---|---|---|---|---|"]
    for m in models:
        r = counts["per_model"][m]
        L.append(f"| {m} | {r['n_recalled']} | {100 * r['recall']:.1f} | {r['per_split'].get('train', 0)} | {r['per_split'].get('val', 0)} | {r['per_split'].get('test', 0)} |")
    L += ["", "| unordered pair | shared facts | train | val | test | flags |", "|---|---|---|---|---|---|"]
    for k, r in counts["pairs"].items():
        L.append(f"| {k.replace('|', ', ')} | {r['n_shared']} | {r['per_split']['train']} | {r['per_split']['val']} | {r['per_split']['test']} | {' '.join(r['flags']) or '–'} |")

    L += ["", "## 3. Per pair under map A (primary map)", "",
          "Cell = validation-selected (ℓA, ℓB) with (donor depth, recipient depth). Test transfer in % with a 95% bootstrap CI (1,000 resamples over facts). "
          "Controls on test at map A's selected cell.", "",
          "| pair | cell | depths | val % | test % [95% CI] | test pairs | random map: 5 seeds (max) | shuffled | recipient mean | no swap | chance | self-swap ref. |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in names:
        s, c = SA[p], SA[p]["controls"]
        t = s["selected"]["test"]
        L.append(f"| {p} | ({s['selected']['layer_A']}, {s['selected']['layer_B']}) | ({s['selected']['depth_A']:.2f}, {s['selected']['depth_B']:.2f}) | "
                 f"{pct(s['selected']['val_acc'])} | {pct(t['mean'])} [{pct(t['lo'])}, {pct(t['hi'])}] | {t['n']} | "
                 f"{' '.join(pct(x) for x in c['random_map_per_seed'])} ({pct(c['random_map_max'])}) | {pct(c['shuffled'])} | {pct(c['recipient_mean'])} | "
                 f"{pct(c['no_swap'])} | {pct(s['same_relation_chance_rate'])} | {pct(s['self_swap_reference_test'])} |")
    L += ["", "Per-pair criteria (test transfer > 0, ≥ 10× best control, ≥ 0.5× self-swap reference), noise floor, and maps reported alongside "
          "(map F at its own validation-selected cell; Registration 2's seeded-completion map at map A's cell).", "",
          "| pair | test % (A) | 10× best control | 0.5× self-swap | criteria | test facts | included | noise floor (batch 1): outcomes changed | map F: cell, test % [95% CI] | seeded completion at A's cell: test % | facts dropped by A at its cell |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in names:
        s, f, nf, sc = SA[p], SF[p]["selected"], SA[p]["noise_floor"], SA[p]["seeded_completion_test_at_A_cell"]
        L.append(f"| {p} | {pct(s['selected']['test']['mean'])} | {pct(10 * s['best_control_acc'])} | {pct(0.5 * s['self_swap_reference_test'])} | "
                 f"{'pass' if s['criteria']['pass'] else 'FAIL'} | {s['shared_facts']['test']} | {'yes' if p in inc else 'no'} | "
                 f"{nf['n_flipped']} of {nf['n']} ({100 * nf['flip_share']:.1f}%){' FLAG' if nf['flagged_over_2pct'] else ''} | "
                 f"({f['layer_A']}, {f['layer_B']}) {pct(f['test']['mean'])} [{pct(f['test']['lo'])}, {pct(f['test']['hi'])}] | {pct(sc['mean'])} | "
                 f"{s['map_at_selected']['n_excluded']} of {s['n_train_used']} |")
    tA = [SA[p]["selected"]["test"]["mean"] for p in names]
    ratio = [SA[p]["selected"]["test"]["mean"] / SA[p]["self_swap_reference_test"] for p in names]
    bc = [SA[p]["best_control_acc"] for p in names]
    L += ["", f"Over the 12 pairs under map A: test transfer {pct(min(tA))}–{pct(max(tA))}% (median {pct(float(np.median(tA)))}); "
          f"transfer / self-swap {min(ratio):.2f}–{max(ratio):.2f} (median {float(np.median(ratio)):.2f}); best control at most {pct(max(bc))}%; "
          f"largest random-map control {pct(max(SA[p]['controls']['random_map_max'] for p in names))}% (stop rule: 3%)."]

    g = gate["gate1c"]
    L += ["", "## 4. Gate 1c and included pairs", "",
          f"**Gate 1c: {'PASS' if g['pass'] else 'FAIL'}** — {g['n_pass']} of 12 pairs meet the per-pair criteria under map A (at least 6 needed). "
          f"Evaluated once, on the complete set of 12 sweeps ({gate['evaluated_at']}).",
          f"Included pairs (criteria met and at least 200 test facts): {len(inc)} of 12"
          + ("." if not gate["included"]["excluded"] else "; left out: " + "; ".join(f"{p} ({', '.join(r)})" for p, r in gate["included"]["excluded"].items()) + "."),
          f"H1–H5 are therefore **{lab}**.", ""]

    with open("results/m3_decisions/decisions.md", encoding="utf-8") as f:
        body = f.read().split("\n", 1)[1]
    L += ["## 5. H1–H5 against their thresholds", body.replace("\n## ", "\n### ").rstrip(), ""]

    times = gpu_times()
    groups = [("3. identity-patch checks", "3_"), ("5. recall (02, 02b)", "5_02"), ("5. keys (03)", "5_03"), ("6. sweeps (04, maps A and F)", "6_sweep")]
    L += ["## 6. GPU time", "", "| step | runs | wall-clock seconds | hours |", "|---|---|---|---|"]
    total = 0
    for title, prefix in groups:
        sel = [t for n, rc, t in times if n.startswith(prefix)]
        total += sum(sel)
        L.append(f"| {title} | {len(sel)} | {sum(sel)} | {sum(sel) / 3600:.2f} |")
    L.append(f"| **total** | | **{total}** | **{total / 3600:.2f}** of the {CAP_HOURS:.0f} h cap |")
    L += ["", "Per sweep (seconds, including model load, self-swap, both maps' grids, test, controls, batch-1 noise floor): "
          + ", ".join(f"{n[len('6_sweep_'):]} {t}" for n, rc, t in times if n.startswith("6_sweep")) + ".",
          "Template, start tokens, position-0 counts, Gate 1c, similarity and decisions ran on the CPU.", ""]
    commits = sorted({MA[p]["git"]["commit"][:7] + (" (dirty)" if MA[p]["git"]["dirty"] else "") for p in names})
    pk = MA[names[0]]["packages"]
    L += ["## 7. Provenance", "",
          f"- Sweep code commit(s): {', '.join(commits)}. GPU: {MA[names[0]]['device']['gpu_name']}. torch {pk['torch']}, transformers {pk['transformers']}, "
          f"tokenizers {pk['tokenizers']}, numpy {pk['numpy']} (the versions of the Milestone 2 runs; each run's `meta.json` has the full list).",
          "- Run directories: `results/m3_template`, `m3_start_tokens`, `m3_identity`, `m3_recall`, `m3_keys`, `m3_sweep/{A_outlier_excluded,F_span_frobenius}/<pair>`, "
          "`m3_position0`, `m3_gate1c`, `m3_similarity/<pair>`, `m3_decisions`.",
          "- Implementation choices and departures from expectations: DEVIATIONS.md, three entries dated 2026-12-06.", ""]
    extra = "notes/m3_report_flags.md"
    if os.path.exists(extra):
        with open(extra, encoding="utf-8") as f:
            L += [f.read().rstrip(), ""]
    with open("notes/m3_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
