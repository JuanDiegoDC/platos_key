# Template T: in-sample check (Milestone 2 surfaces under map A)

T sha256 (100 little-endian float64 values, C order): `94a2a4c7c56ce1088cd678b57a01639c559fdd3bb139a09abc683ff4aa28e8fa`

| pair | Spearman ρ(T, validation surface) | template-selected cell |
|---|---|---|
| qwen2.5-7b__to__mistral-7b-v0.3 | 0.889 | (23, 10) |
| qwen2.5-7b__to__gemma-2-9b | 0.936 | (23, 14) |
| qwen2.5-7b__to__falcon3-7b | 0.941 | (23, 9) |
| mistral-7b-v0.3__to__qwen2.5-7b | 0.894 | (26, 9) |
| mistral-7b-v0.3__to__gemma-2-9b | 0.965 | (26, 14) |
| mistral-7b-v0.3__to__falcon3-7b | 0.940 | (26, 9) |
| gemma-2-9b__to__qwen2.5-7b | 0.894 | (34, 9) |
| gemma-2-9b__to__mistral-7b-v0.3 | 0.903 | (34, 10) |
| gemma-2-9b__to__falcon3-7b | 0.952 | (34, 9) |
| falcon3-7b__to__qwen2.5-7b | 0.909 | (23, 9) |
| falcon3-7b__to__mistral-7b-v0.3 | 0.891 | (23, 10) |
| falcon3-7b__to__gemma-2-9b | 0.956 | (23, 14) |

Median 0.923, range 0.889 to 0.965 (in sample).
