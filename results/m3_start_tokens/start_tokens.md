# Start-token status of the Milestone 3 tokenizers (read before any recall run)

| model | adds a start token | token | position-0 prompts, all facts (primary) | first tokens of the first prompt |
|---|---|---|---|---|
| meta-llama/Llama-3.1-8B | yes | <|begin_of_text|> | 0 (0) | `<|begin_of_text|> Mon ell ĠChemical` |
| allenai/OLMo-2-1124-7B | no | – | 44 (35) | `Mon ell ĠChemical ĠS` |
| deepseek-ai/deepseek-llm-7b-base | no | – | 55 (44) | `Mon ell ĠChemical ĠS` |
| Qwen/Qwen3-8B-Base | no | – | 44 (35) | `Mon ell ĠChemical ĠS` |

Prompts: 11684 facts of results/m1_facts_v2/facts.parquet (before recall). Position 0 = the last subject token is the first token of the sequence.
