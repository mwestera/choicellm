| model | prompt | metric | value | notes |
|---|---|---|---|---|
| HuggingFaceTB_SmolLM2-360M-Instruct | categorical_chat | accuracy | 0.50 |  |
| HuggingFaceTB_SmolLM2-360M-Instruct | categorical_names_chat | accuracy | 0.75 |  |
| HuggingFaceTB_SmolLM2-360M-Instruct | comparative_chat | concrete−abstract (fraction of scale) | 0.01 |  |
| HuggingFaceTB_SmolLM2-360M-Instruct | scalar10_chat | concrete−abstract (fraction of scale) | -0.01 | prefix-ambiguous labels |
| HuggingFaceTB_SmolLM2-360M-Instruct | scalar_chat | concrete−abstract (fraction of scale) | 0.06 |  |
| HuggingFaceTB_SmolLM2-360M | categorical | accuracy | 0.50 |  |
| HuggingFaceTB_SmolLM2-360M | categorical_names | accuracy | 0.69 |  |
| HuggingFaceTB_SmolLM2-360M | comparative | concrete−abstract (fraction of scale) | 0.00 |  |
| HuggingFaceTB_SmolLM2-360M | scalar | concrete−abstract (fraction of scale) | 0.15 |  |
| HuggingFaceTB_SmolLM2-360M | scalar10 | concrete−abstract (fraction of scale) | -0.03 | prefix-ambiguous labels |
| Qwen_Qwen2.5-0.5B | categorical | accuracy | 1.00 | cache partially used |
| Qwen_Qwen2.5-0.5B | categorical_names | accuracy | 0.50 |  |
| Qwen_Qwen2.5-0.5B | comparative | concrete−abstract (fraction of scale) | -0.01 |  |
| Qwen_Qwen2.5-0.5B | scalar | concrete−abstract (fraction of scale) | 0.05 |  |
| Qwen_Qwen2.5-0.5B | scalar10 | concrete−abstract (fraction of scale) | 0.02 | prefix-ambiguous labels |
| Qwen_Qwen2.5-3B | categorical | accuracy | 1.00 | cache partially used |
| Qwen_Qwen2.5-3B | scalar | concrete−abstract (fraction of scale) | 0.77 |  |
| Qwen_Qwen3-0.6B | categorical_chat | accuracy | 0.94 | cache partially used |
| Qwen_Qwen3-0.6B | categorical_names_chat | accuracy | 0.94 | cache partially used |
| Qwen_Qwen3-0.6B | comparative_chat | concrete−abstract (fraction of scale) | 0.05 | cache partially used |
| Qwen_Qwen3-0.6B | scalar10_chat | concrete−abstract (fraction of scale) | 0.12 | prefix-ambiguous labels; cache partially used |
| Qwen_Qwen3-0.6B | scalar_chat | concrete−abstract (fraction of scale) | 0.18 | cache partially used |
| qwen3-30b-a3b-base-q8-llamacpp | categorical | accuracy | 0.75 |  |
| qwen3-30b-a3b-base-q8-llamacpp | categorical_names | — | nan | crashed: RuntimeError: The server returned no valid logprobs at all (all null/NaN): the m |
| qwen3-30b-a3b-base-q8-llamacpp | comparative | concrete−abstract (fraction of scale) | 0.58 |  |
| qwen3-30b-a3b-base-q8-llamacpp | scalar | concrete−abstract (fraction of scale) | 0.84 |  |
| qwen3-30b-a3b-base-q8-llamacpp | scalar10 | concrete−abstract (fraction of scale) | 0.81 |  |
| qwen3-8b-q4km-llamacpp | categorical | accuracy | 1.00 |  |
| qwen3-8b-q4km-llamacpp | categorical_chat | accuracy | 1.00 |  |
| qwen3-8b-q4km-llamacpp | comparative | concrete−abstract (fraction of scale) | 0.63 |  |
| qwen3-8b-q4km-llamacpp | comparative_chat | concrete−abstract (fraction of scale) | 0.74 |  |
| qwen3-8b-q4km-llamacpp | scalar | concrete−abstract (fraction of scale) | 0.79 |  |
| qwen3-8b-q4km-llamacpp | scalar10 | — | nan | prefix-ambiguous labels; crashed: ValueError: The choice labels ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10' |
| qwen3-8b-q4km-llamacpp | scalar10_chat | — | nan | prefix-ambiguous labels; crashed: ValueError: The choice labels ['1', '2', '3', '4', '5', '6', '7', '8', '9', '10' |
| qwen3-8b-q4km-llamacpp | scalar_chat | concrete−abstract (fraction of scale) | 0.67 |  |
| unsloth_Llama-3.2-1B-Instruct | categorical_chat | accuracy | 0.50 |  |
| unsloth_Llama-3.2-1B-Instruct | categorical_names_chat | accuracy | 0.88 |  |
| unsloth_Llama-3.2-1B-Instruct | comparative_chat | concrete−abstract (fraction of scale) | -0.00 |  |
| unsloth_Llama-3.2-1B-Instruct | scalar10_chat | concrete−abstract (fraction of scale) | -0.07 |  |
| unsloth_Llama-3.2-1B-Instruct | scalar_chat | concrete−abstract (fraction of scale) | -0.08 |  |
| unsloth_Llama-3.2-1B | categorical | accuracy | 0.94 | cache partially used |
| unsloth_Llama-3.2-1B | categorical_names | accuracy | 0.94 |  |
| unsloth_Llama-3.2-1B | comparative | concrete−abstract (fraction of scale) | 0.00 |  |
| unsloth_Llama-3.2-1B | scalar | concrete−abstract (fraction of scale) | 0.08 |  |
| unsloth_Llama-3.2-1B | scalar10 | concrete−abstract (fraction of scale) | 0.14 |  |
| unsloth_gemma-3-1b-it | categorical_chat | accuracy | 0.75 |  |
| unsloth_gemma-3-1b-it | categorical_names_chat | accuracy | 0.81 |  |
| unsloth_gemma-3-1b-it | comparative_chat | concrete−abstract (fraction of scale) | -0.20 |  |
| unsloth_gemma-3-1b-it | scalar10_chat | concrete−abstract (fraction of scale) | -0.08 | prefix-ambiguous labels |
| unsloth_gemma-3-1b-it | scalar_chat | concrete−abstract (fraction of scale) | 0.10 |  |
| unsloth_gemma-3-1b-pt | categorical | accuracy | 0.94 |  |
| unsloth_gemma-3-1b-pt | categorical_names | accuracy | 1.00 |  |
| unsloth_gemma-3-1b-pt | comparative | concrete−abstract (fraction of scale) | 0.01 |  |
| unsloth_gemma-3-1b-pt | scalar | concrete−abstract (fraction of scale) | 0.06 |  |
| unsloth_gemma-3-1b-pt | scalar10 | concrete−abstract (fraction of scale) | 0.03 | prefix-ambiguous labels |
