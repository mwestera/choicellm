# Changelog

## Unreleased

- Comparative mode is now `multiple-choice` (`mode: comparative` still accepted; `choicellm-template
  --multiple-choice`): options that differ per item, as input columns `option1..optionN` (or a headerless CSV with
  just these; JSONL: a list under `"options"`). Other input columns are copied to the output, and the
  `prompt_format` and examples may use them, e.g. `{question}`. Output: the input columns, `pred`, `probs` (no
  `choices`, `prob`).
- Sampling comparisons moved out of `choicellm`, into `choicellm-compare sample` (writes the comparisons as CSV,
  the input for `choicellm`); `choicellm-compare aggregate` is `choicellm-aggregate` (which remains), taking the
  target's probability from its `position`. Gone from `choicellm`: `--n-comparisons`, `--compare-to`,
  `--compare-deterministic` (now `--deterministic`), `--all-positions`, `--seed`. An example's target beyond
  `n_choices` is now moved deterministically (no seed).
- Input is CSV by default (no `--csv` needed): one column, with or without an `item` header (a first line `item`
  is now a header), or with a header for prompts with columns. Invalid CSV, or rows with an unexpected number of
  columns, stop with an error. For plain text, one item per line: `--input-lines` (resuming an earlier plain-text
  run needs it). Blank lines in CSV are skipped. `--newlines` is gone.
- JSONL input (detected from the first line being a JSON object): keys as in a CSV header.
- Local models: a batch that runs out of GPU memory is split in halves and retried (no reload needed), and batches
  that size are split from then on. An item that doesn't fit even on its own stops the run, unless `--skip-oom`: then
  its row gets empty results, with a warning (`choicellm-aggregate` ignores such rows). So after such a stop:
  `--resume --skip-oom`. On servers, `--skip-oom` likewise skips prompts longer than the server's context.
- Servers: a prompt too long for the server no longer makes choicellm lower the number of top logprobs it asks for,
  for the rest of the run.

## 0.4.3

- `choicellm-template my_prompt.yaml` shows the prompt as the model sees it (examples filled in, `{}` for the item).
- Without an input file and with nothing piped to stdin, `choicellm` warns and asks for items to be typed (it used
  to wait silently).
- The version is set only in `src/choicellm/__init__.py`; `pyproject.toml` reads it from there.
- Input with several columns: a `prompt_format` may use fields besides `{item}`, like `{title}`; these are columns
  of a CSV input with a header row (and keys of the few-shot examples). The output then has all input columns
  instead of `target`.
- A prompt file's own top-level keys can be used as `{key}` in `system_prompt`/`prompt_format`, in every mode (before:
  scalar only), also in per-category prompts; their text may contain fields itself (`{scale}`, `{category}`, ...).
  Comparative system prompts are now formatted too (literal braces: `{{`, `}}`). Scalar `prompt_format`s may use
  `{scale}`, `{scale_min}`, `{scale_max}`; categorical ones `{categories}`.
- Input columns, and top-level keys, named like fields that choicellm (or the prompt file) fills in, e.g. `n` or
  `label_hint`, are not used in the prompt; with a warning.
- A field that nothing defines, like `{blabla}` (not choicellm, a top-level key, or an example key/input column), is
  kept as literal text, with a warning suggesting `{{blabla}}`. Literal braces (`{{`, `}}`) in a `prompt_format` now
  work (they used to break the final question).
- Few-shot examples can be in a CSV file (`examples: fewshot.csv`, relative to the prompt file): input columns, a
  target value per category (empty if not given), and `include-in` or `exclude-from` with
  `;`-separated categories.
  `choicellm-template prompt.yaml --extract-fewshot-to fewshot.csv > new_prompt.yaml` moves them there (comments and
  layout of the prompt file are kept). `--resume` also checks that this CSV file hasn't changed.

## 0.4.2

- having unused few-shot examples in the prompt.yaml file no longer gives an error.

## 0.4.1

- remove some unnecessary copying of shared prompt start, which was found to save time.
- llama.cpp: optional pinning of each category (prompt start) to its own slots, `CHOICELLM_PIN_SLOTS=1`; helps only
  with separate KV caches per slot (`--no-kv-unified`), not with `--kv-unified` (with its RAM cache: much slower).
- `--categories` is now `--categories-subset`.
- Warnings for keys a prompt file doesn't use (typos, or keys of another mode; they're ignored), and, on
  `--resume`, for settings in `<output>.meta.json` that no longer apply.
- Options are checked against the prompt file: comparative ones (`--seed`, `--n-comparisons`, ...) only for
  comparative prompts, `--categories-subset` only for multi-label prompt sets; others are an error, and absent from
  `--help` (given `--prompt`) and from `<output>.meta.json`.
- `--base-url` must include the path (`/v1`): without it, llama.cpp answered `/completions` in its own format.
- With `--base-url`, `--model` defaults to the server's model; an unreachable server is an error at once.
- Local models: batches hold items of similar length (sorted within a window of 16 batches per category), so much
  less padding when item lengths vary: 1.6-2.2x faster on a trial set (batch size 8-32).
- `--check-server [N]`: checks a self-hosted server setup once, comparing N requests (default 150) concurrently vs
  one at a time without prompt cache; catches small shifts of many results (as with llama.cpp `--kv-unified` and
  16+ slots), which the spot checks during a run miss.
- Spot checks are off by default (`--no-check` is gone); `--do-spot-checks` turns them on, and they now check the
  first segments of a run, then only every 64th.
- Requests to servers are dispatched continuously (no pause for every segment of 16 x concurrency requests).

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
