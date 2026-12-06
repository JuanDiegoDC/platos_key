
## 8. Flags

1. **DeepSeek adds no start token.** Registration 3 expected `deepseek-llm-7b-base` to add one; its tokenizer adds none. So only Llama-3.1-8B adds a start token, no pair has two start-token models, and **H5(c) is untestable**. No pipeline change (DEVIATIONS.md, 2026-12-06).
2. **H5(a) fails because of OLMo-2.** OLMo-2 is an affected model (8 position-0 training facts), but its position-0 keys are small (about 0.3× the layer median; 0 of 16 grid layers at ≥ 10×). Qwen3 behaves as predicted (14 of 18 layers; median ratio about 44×). Consistently, map A drops no fact for Llama↔OLMo-2 and A = F there (gain 0.0). H5(b) is met (median gain +9.1 points), driven by pairs with Qwen3 as recipient (+31.6, +26.7, +12.6) and several others; H5 as a whole is **not supported**.
3. **Gain of A over F without an affected model.** Llama→DeepSeek gains +8.4 points and DeepSeek→Llama +4.0, although DeepSeek (3 position-0 training facts) is below the "affected" count; map A drops 3 training facts there.
4. **Noise floor.** Llama→Qwen3: 8 of 269 test outcomes (3.0%) change between batch 64 and batch 1; every other pair is at or below 1.3%.
5. **Shared facts under 1,500** for four unordered pairs (1,115 to 1,349); all have at least 200 test facts (225 to 341), so all 12 pairs are included. No CounterFact-style fallback was applied (Registration 3 fixes the data).
6. **H3 misses**: template cell more than 5 points below the validation cell for Llama→Qwen3 (−5.6) and DeepSeek→Qwen3 (−9.4); both have Qwen3 as recipient, whose peak is deeper (about 0.45) than the template's (about 0.35).
7. **H4 misses** of mutual kNN and CKA are descriptive; raw CKA for Llama, DeepSeek misses by 0.780 (its peak sits in a far corner; ρ with transfer −0.747 for Llama→DeepSeek).
8. **DeepSeek decoder** emits U+FFFD for 13 accented letters, so 24 primary facts cannot be recalled by it; encoding and positions are correct (DEVIATIONS.md).
9. **Implementation choices** not fixed by Registration 3 (standard batches of 64, shuffled control within map A's kept facts, H3 judged on the absolute difference, H5(a) judged on every position-0 key, H5(b)/(c) on included pairs) were recorded in DEVIATIONS.md before the sweeps.
10. **Metadata**: `meta.json` of recall, keys and position-0 says `dirty: true` because the tracked step log `results/m3_logs/gpu_time.log` was being appended; code was unchanged from the recorded commit. The log was untracked before the sweeps, whose metadata is clean.
11. **Disk**: Milestone 2 weights of Gemma-2-9B and Qwen2.5-7B were deleted from the Hugging Face cache (tokenizers, results and keys kept).
12. **Not run**: a sweep smoke test on two Milestone 2 models was not executed (it would have loaded models outside the four); it was replaced by a CPU test on the tiny random test model. No model other than the four was loaded.
13. Test-pair counts (e.g. 322) can be below test-fact counts (325): transfer is scored on the donor facts for which the seeded pairing found a recipient prompt; the cause of each unpaired fact was not checked individually in this block.
