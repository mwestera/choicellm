# Changelog

## 0.4.1

- remove some unnecessary copying of shared prompt start, which was found to save time.
- more explicit slot-pinning for openai-style server for shared prompt start caching.
- `--categories` is now `--categories-subset`.
- Warnings for keys a prompt file doesn't use (typos, or keys of another mode; they're ignored), and, on
  `--resume`, for settings in `<output>.meta.json` that no longer apply.
- Options are checked against the prompt file: comparative ones (`--seed`, `--n-comparisons`, ...) only for
  comparative prompts, `--categories-subset` only for multi-label prompt sets; others are an error, and absent from
  `--help` (given `--prompt`) and from `<output>.meta.json`.
- `--base-url` must include the path (`/v1`): without it, llama.cpp answered `/completions` in its own format.
- With `--base-url`, `--model` defaults to the server's model; an unreachable server is an error at once.

## 0.4.0

Results differ from 0.3.0 (scoring changed); `<output>.meta.json` records the version.

- **Scoring:** a label's probability is the product of its tokens' probabilities over the whole vocabulary (was:
  renormalized over the candidate tokens per step). Labels may be several tokens; a label that is a token-prefix of
  another ('1' vs '10') gets the probability of *not* continuing.
- **Label tokenization** is anticipated per prompt: e.g. the space before a digit, a separate token for most
  tokenizers, is appended to the prompt (was: `' ' + label` for plain-text prompts).
- **Prompt sets:** `mode: categorical` with `exclusive: false` (multi-label): one prompt per category, examples listed
  once with target values per category (`include-in`/`exclude-from`), one output row per item; `--categories` to run
  a subset; `choicellm-template --categorical --multi`. Templates are YAML now (`choicellm-template` writes YAML;
  JSON is still read; PyYAML is a dependency); `choicellm-json-to-yaml` converts old prompts, and combines several
  scalar prompts (one per category) into one prompt set.
- **Categorical:** without `"labels"`, the model answers with the category names (was: A, B, C).
  **Comparative:** `"labels": "options"` makes the options themselves the answers.
- **API backend:** plain-text prompts via `/completions` (base models on llama.cpp/vLLM); multi-token labels (chat:
  pre-filled replies, self-hosted only); tokenizer taken from the server (`/tokenize`), so `--tokenizer` is rarely
  needed but required if none is found; logit_bias only for OpenAI, with exact correction; retries while the server
  is unreachable.
- **Throughput:** `--batch-size`: batched forward passes for local models; concurrent requests for APIs (default:
  8 for OpenAI, slots + 2 for llama.cpp), spot-checked against sequential results on self-hosted servers, as
  llama.cpp with ROCm gave wrong results (`--no-check` to skip).
- **Long runs:** `--resume`; `<output>.meta.json` with settings, seed, versions, server info and timing per session
  (items/s, requests or forward passes, spot checks, retries); a progress line every 5 minutes; clear error (after
  waiting up to 2 minutes) if a `--base-url` server can't be reached.
- Fixes: chat prompt cache prefix; transformers 5 cache API; reversed categorical template examples; CSV line
  endings (`\n`).
