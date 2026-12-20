"""Local Huggingface transformers backend (requires the 'local' extra: torch + transformers)."""
import copy
import functools
import gc
import itertools
import logging
from typing import Iterable, Iterator, Optional

import torch
import transformers

from .base import (ItemTooLarge, describe_step, label_logprobs, label_prefixes, log_item, needs_space, plan_label_tokens,
                   softmax)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class TransformersBackend:
    """
    Local Huggingface causal LM (base or chat). Reads the model's logits directly to obtain the
    probability of each multiple-choice label -- no sampling, so results are deterministic.

    The label tokens are anticipated per prompt (see base.plan_label_tokens): e.g. for a base model
    continuing 'Rating:', Llama-3 would emit ' A' as one token but ' 3' as ' ' + '3', in which case
    the ' ' is appended to the prompt and '3' is scored. Single-token labels thus take one forward
    pass per item; multi-token labels (e.g. 'concrete' as ' con' 'crete') take one more per distinct label
    prefix. A label's probability is the product of its tokens' probabilities (see base.label_logprobs).

    Prompts are processed in batches (`probs_batch`): all the sequences needed for a batch of items --
    including the extra label prefixes of multi-token labels -- go through the model `batch_size` at a
    time, left-padded, on top of the KV cache of the prompt start that all items share.

    Out of memory: a batch is split in halves (recursively), and batches at least that size (sequences x length) are
    split from then on. A sequence that doesn't fit even alone raises ItemTooLarge, or with `skip_oom` gives None.
    (After a PyTorch OOM error the model is fine; only the failed pass's tensors must be released.)
    """

    CONTEXT_CHARS = 200   # how much of the prompt's tail to use when anticipating the label tokenization
    LOG_TOP_N = 5         # top tokens per step in the log line (with -v)
    SORT_WINDOW_BATCHES = 16   # batches per category sorted by length together (trial data: 2.8x -> 1.2x padding)

    def __init__(self, model_name, labels, prompt_start_for_cache=None, dtype=None, batch_size=8,
                 prompt_starts_for_cache=None, skip_oom=False):
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_name, clean_up_tokenization_spaces=False)
        self.labels = [l.strip() for l in labels]
        self.batch_size = batch_size
        self.skip_oom = skip_oom
        self.model = load_causal_lm(model_name, dtype=dtype)
        self.model.eval()
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        # One KV cache per prompt start shared by many items (several for multi-label: one per category).
        starts = list(prompt_starts_for_cache or []) + ([prompt_start_for_cache] if prompt_start_for_cache else [])
        self.caches = [create_cache(self.model, self.tokenizer, start) for start in starts if start]
        self._last_plan = None
        self._reported_cache_misses = set()
        self.n_forward_passes = self.n_sequences = 0
        self.oom_tokens = float('inf')   # the smallest batch size (sequences x length) that ran out of memory
        self.n_oom = self.n_skipped = 0

    def stats(self) -> dict:
        return {'forward_passes': self.n_forward_passes, 'sequences': self.n_sequences, 'batch_size': self.batch_size,
                'out_of_memory': self.n_oom, 'skipped_oom': self.n_skipped}

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def probs(self, prompt, labels=None) -> list[float]:
        return self.probs_batch([prompt], [labels])[0]

    def probs_iter(self, queries: Iterable[tuple]) -> Iterator[list[float]]:
        """For (prompt, labels or None) pairs, the label probabilities, in order, a window of queries at a time."""
        queries = iter(queries)
        # Batches hold sequences of one cached prompt start (category), of similar lengths (probs_batch sorts them):
        # take several batches' worth per category, else each batch gets whatever lengths come, padded to the longest.
        window = self.batch_size * max(len(self.caches), 1) * self.SORT_WINDOW_BATCHES
        while batch := list(itertools.islice(queries, window)):
            prompts, labels = zip(*batch)
            yield from self.probs_batch(prompts, labels)

    def probs_batch(self, prompts, labels_per_prompt=None) -> list[Optional[list[float]]]:
        """Label probabilities per prompt; labels per prompt (None: the backend's labels). None for a prompt skipped
        for lack of memory (skip_oom)."""
        labels_per_prompt = labels_per_prompt or [None] * len(prompts)
        # 1. For each prompt: its token ids, and which label tokens to score after it.
        plans, n_suffix = [], []
        for prompt, labels in zip(prompts, labels_per_prompt):
            labels = [l.strip() for l in labels] if labels else self.labels
            text, prompt_ids = render(self.tokenizer, prompt)
            suffix, labels_tokenized = plan_label_tokens(
                self.encode, text[-self.CONTEXT_CHARS:], labels, space=needs_space(prompt))
            self._log_plan(suffix, labels_tokenized)
            plans.append((tuple(prompt_ids + suffix), labels_tokenized))
            n_suffix.append(len(suffix))

        # 2. All (prompt + label prefix) sequences whose next-token distribution we need, with their candidates.
        needed = {}
        for ids, labels_tokenized in plans:
            for prefix, _, next_token_ids in label_prefixes(tuple(tuple(t) for t in labels_tokenized)):
                needed.setdefault(ids + prefix, set()).update(next_token_ids)

        # 3. Run them through the model in batches; keep the candidates' log-probabilities (over the whole vocabulary).
        next_logprobs, next_top = {}, {}
        logging_steps = logging.getLogger().isEnabledFor(logging.INFO)
        # Batch sequences that share a cached prompt start, similar lengths together (less padding).
        sequences = sorted(needed, key=lambda s: (self._best_cache(s), len(s)))
        chunks = [list(group) for _, group in itertools.groupby(sequences, key=self._best_cache)]
        chunks = [group[i:i + self.batch_size] for group in chunks for i in range(0, len(group), self.batch_size)]
        for chunk in chunks:
            for seq, row in zip(chunk, self._logits_splitting_on_oom(chunk)):
                if row is None:   # out of memory even alone (skip_oom)
                    continue
                logprobs = torch.log_softmax(row.float(), dim=-1)
                candidates = sorted(needed[seq])
                next_logprobs[seq] = dict(zip(candidates, logprobs[candidates].tolist()))
                if logging_steps:   # the model's own top tokens, for the log
                    top = logprobs.topk(self.LOG_TOP_N)
                    next_top[seq] = [(self.piece(i), lp) for lp, i in zip(top.values.tolist(), top.indices.tolist())]

        # 4. Combine into label probabilities per prompt.
        results = []
        for prompt, (ids, labels_tokenized), n_appended in zip(prompts, plans, n_suffix):
            prefixes = [p for p, _, _ in label_prefixes(tuple(tuple(t) for t in labels_tokenized))]
            if any(ids + p not in next_logprobs for p in prefixes):
                self.n_skipped += 1
                results.append(None)
                continue
            results.append(softmax(label_logprobs(
                labels_tokenized, lambda prefix, _, ids=ids: next_logprobs[ids + tuple(prefix)])))
            if logging_steps:
                log_item(prompt, [describe_step(next_top[ids + p], ''.join(map(self.piece, ids[len(ids) - n_appended:] + p)))
                                  for p in prefixes])
        return results

    def _logits_splitting_on_oom(self, chunk: list[tuple]) -> list:
        """Next-token logits after each sequence (see last_logits), splitting the batch in halves when memory runs out.
        None for a sequence that doesn't fit even alone (with skip_oom; else ItemTooLarge)."""
        n_tokens = len(chunk) * max(map(len, chunk))
        if len(chunk) > 1 and n_tokens >= self.oom_tokens:   # known to be too much: split right away
            return self._split(chunk)
        try:
            return list(self.last_logits([list(s) for s in chunk]))
        except Exception as e:
            if not is_out_of_memory(e):
                raise
            error = f'{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ""}'
        # Retry only out here: inside `except`, the traceback still references the failed pass's tensors.
        free_memory()
        self.n_oom += 1
        if len(chunk) > 1:
            if n_tokens < self.oom_tokens:
                logging.warning(f'WARNING: Out of memory on a batch of {len(chunk)} sequences of up to '
                                f'{max(map(len, chunk))} tokens; splitting it, and batches this size from now on.')
            self.oom_tokens = min(self.oom_tokens, n_tokens)
            return self._split(chunk)
        if not self.skip_oom:
            raise ItemTooLarge(f'Out of memory even for a single sequence of {n_tokens} tokens ({error}).')
        logging.info(f'Out of memory even for a single sequence of {n_tokens} tokens: skipping its item.')
        return [None]

    def _split(self, chunk):
        half = (len(chunk) + 1) // 2
        return self._logits_splitting_on_oom(chunk[:half]) + self._logits_splitting_on_oom(chunk[half:])

    @functools.lru_cache(maxsize=65536)
    def _best_cache(self, sequence: tuple) -> int:
        """Index of the cached prompt start sharing the longest prefix with `sequence` (0 if there are none)."""
        if len(self.caches) <= 1:
            return 0
        sequence = tuple(sequence)
        return max(range(len(self.caches)), key=lambda i: _common_prefix_length(self.caches[i][1], sequence[:-1]))

    def piece(self, token_id: int) -> str:
        """A token as text, keeping a leading space (decoding a lone sentencepiece '▁' would give '')."""
        token = self.tokenizer.convert_ids_to_tokens(token_id)
        return token.replace('Ġ', ' ').replace('▁', ' ').replace('Ċ', '\n') if isinstance(token, str) else str(token)

    @torch.no_grad()
    def last_logits(self, sequences: list[list[int]]) -> "torch.Tensor":
        """Next-token logits after each sequence, as a [batch, vocab] tensor: one forward pass for the batch."""
        self.n_forward_passes += 1
        self.n_sequences += len(sequences)
        n_cached, past = 0, None
        if self.caches:
            i_cache = self._best_cache(tuple(sequences[0]))
            cache, cache_ids = self.caches[i_cache]
            n_cached = min(_common_prefix_length(cache_ids, s[:-1]) for s in sequences)   # feed >= 1 token
            if n_cached < len(cache_ids) and i_cache not in self._reported_cache_misses:
                self._reported_cache_misses.add(i_cache)
                # A token or two can differ where the item joins the prompt start (merged tokens): harmless.
                level = logging.WARNING if len(cache_ids) - n_cached > 4 else logging.INFO
                logging.log(level, f'The cached prompt start is not an exact token-prefix of the prompt: only '
                                   f'{n_cached} of its {len(cache_ids)} tokens are reused, the rest is recomputed '
                                   f'for every item.')
            if n_cached > 0:
                past = _copy_sharing_tensors(cache)
                if n_cached < len(cache_ids):
                    past.crop(n_cached - len(cache_ids))   # negative = drop that many tokens (transformers >= 5 needs this form)
                if len(sequences) > 1:
                    _repeat_batch(past, len(sequences))

        # Left-pad the uncached remainders, so that every row's last token is at the end.
        rests = [s[n_cached:] for s in sequences]
        length = max(len(r) for r in rests)
        input_ids = torch.tensor([[self.pad_id] * (length - len(r)) + r for r in rests], device=DEVICE)
        new_mask = torch.tensor([[0] * (length - len(r)) + [1] * len(r) for r in rests], device=DEVICE)
        attention_mask = torch.cat([torch.ones(len(rests), n_cached, dtype=torch.long, device=DEVICE), new_mask], dim=1)
        position_ids = (new_mask.cumsum(dim=1) - 1).clamp(min=0) + n_cached

        output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past,
            use_cache=past is not None,
            logits_to_keep=1,   # only the last position: full logits would be batch x length x vocab
        )
        return output.logits[:, -1, :]

    def _log_plan(self, suffix, labels_tokenized):
        plan = (tuple(suffix), tuple(map(tuple, labels_tokenized)))
        if plan != self._last_plan:
            self._last_plan = plan
            message = f'Label tokens {[[self.piece(i) for i in t] for t in labels_tokenized]}'
            if suffix:
                appended = ''.join(map(self.piece, suffix))
                message += f', after appending {appended!r} to the prompt'
            logging.info(message + '.')


def is_out_of_memory(e: Exception) -> bool:
    """A (recoverable) PyTorch out-of-memory error: CUDA/ROCm, or the RuntimeErrors of MPS and the CPU allocator."""
    if isinstance(e, getattr(torch, 'OutOfMemoryError', torch.cuda.OutOfMemoryError)):
        return True
    message = str(e).lower()
    return isinstance(e, RuntimeError) and ('out of memory' in message or "can't allocate memory" in message)


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif getattr(torch, 'mps', None) and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def render(tokenizer, prompt) -> tuple[str, list[int]]:
    """The prompt as text (for anticipating label tokenization) and as token ids."""
    if isinstance(prompt, str):
        return prompt, tokenizer(prompt)['input_ids']
    text = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return text, tokenizer.encode(text, add_special_tokens=False)   # the chat template already contains e.g. BOS


def _common_prefix_length(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _copy_sharing_tensors(cache):
    """
    A copy of the cache that shares its tensors, instead of a deep copy. Safe because dynamic cache layers only
    replace their tensors (torch.cat, slicing, repeat_interleave), never write into them.
    """
    layers = getattr(cache, 'layers', None)
    if not layers or not all(isinstance(layer, transformers.cache_utils.DynamicLayer) for layer in layers):
        return copy.deepcopy(cache)   # unknown cache type: play safe
    memo = {id(t): t for layer in layers for t in vars(layer).values() if isinstance(t, torch.Tensor)}
    return copy.deepcopy(cache, memo)


def _repeat_batch(cache, n):
    """
    Repeat the single-row cache n times in the batch dimension: as views (expand) where possible, so the only copy
    is the one the model makes anyway when appending the new tokens (torch.cat).
    """
    plain = (transformers.cache_utils.DynamicLayer, transformers.cache_utils.DynamicSlidingWindowLayer)
    for layer in getattr(cache, 'layers', None) or [cache]:
        if type(layer) in plain:
            if layer.is_initialized:
                layer.keys = layer.keys.expand(n, *layer.keys.shape[1:])
                layer.values = layer.values.expand(n, *layer.values.shape[1:])
        else:   # other layer types may hold more state: copy
            layer.batch_repeat_interleave(n)


def load_causal_lm(model_name, dtype=None):
    """
    Load a causal LM, placing it on the available device. Quantized models (e.g. bitsandbytes 4/8-bit)
    must not be moved with `.to(...)`, so they are placed via device_map instead: whole on that one device, like
    unquantized ones. (Not device_map='auto': it keeps a memory margin, so a model that just fits, e.g. a 70B 4-bit
    in 48 GB, gets partly offloaded to the CPU, which bitsandbytes refuses.)
    """
    logging.info(f'Loading model on device: {DEVICE}')
    if DEVICE == 'cpu':
        logging.warning(
            'WARNING: No CUDA GPU available to PyTorch, running on CPU (this can be very slow). '
            'If you do have an NVIDIA GPU, your installed PyTorch build likely does not match your driver: '
            'a torch built for a newer CUDA than your driver supports silently falls back to CPU. '
            'Install a matching build from https://pytorch.org/get-started/locally/ '
            '(check your driver\'s max CUDA version with `nvidia-smi`).'
        )

    config = transformers.AutoConfig.from_pretrained(model_name)
    quantization = getattr(config, 'quantization_config', None)

    kwargs = {}
    if dtype:   # e.g. 'auto', 'float32', 'float16', 'bfloat16'
        # transformers >= 4.56 calls this `dtype` (and deprecates `torch_dtype`)
        new_name = tuple(int(x) for x in transformers.__version__.split('.')[:2]) >= (4, 56)
        kwargs['dtype' if new_name else 'torch_dtype'] = dtype

    if quantization is None:
        return transformers.AutoModelForCausalLM.from_pretrained(model_name, **kwargs).to(DEVICE)
    device = torch.cuda.current_device() if DEVICE == 'cuda' else DEVICE
    model = transformers.AutoModelForCausalLM.from_pretrained(model_name, device_map={'': device}, **kwargs)
    if decompressed_on_first_forward(quantization):
        decompress_now(model, model_name)
    return model


def decompressed_on_first_forward(quantization) -> bool:
    """
    A compressed-tensors checkpoint (e.g. int4 'pack-quantized', fp8 'float-quantized', as made by llm-compressor for
    vLLM): transformers loads it compressed, but on the first forward pass decompresses the whole model, to stay.
    """
    q = quantization if isinstance(quantization, dict) else quantization.to_dict()
    return q.get('quant_method') == 'compressed-tensors' and q.get('format', 'dense') != 'dense'


def decompress_now(model, model_name):
    """
    Trigger the decompression with a one-token forward pass, so that a model that doesn't fit decompressed fails right
    away, clearly; and so that the first real batch doesn't run out of memory (which would make batches smaller for
    the rest of the run).
    """
    logging.info('Decompressing the compressed-tensors model (transformers does this on the first forward pass).')
    try:
        with torch.no_grad():
            model(input_ids=torch.zeros((1, 1), dtype=torch.long, device=DEVICE), logits_to_keep=1)
        return
    except Exception as e:
        if not is_out_of_memory(e):
            raise
    free_memory()
    raise SystemExit(
        f'Out of memory decompressing {model_name}. It is a compressed-tensors checkpoint (made for vLLM): transformers '
        f'has no kernels for running it compressed, so it decompresses the whole model on the first forward pass, to '
        f'about 2 bytes per parameter (e.g. ~62 GB for 31B). Instead, serve a GGUF of the model with llama-server, or '
        f'this checkpoint with vLLM (both via --base-url), or use a bitsandbytes 4-bit version of the model.')


def create_cache(model, tokenizer, common_start) -> tuple["transformers.DynamicCache", list[int]]:
    """KV cache for the prompt start shared by all items, and the token ids it covers."""
    if isinstance(common_start, str):
        ids = tokenizer(common_start)['input_ids']
    else:   # the examples so far, without a generation prompt (the next turn is the user's)
        text = tokenizer.apply_chat_template(common_start, add_generation_prompt=False, tokenize=False, enable_thinking=False)
        ids = tokenizer.encode(text, add_special_tokens=False)
    with torch.no_grad():
        cache = model(input_ids=torch.tensor([ids], device=DEVICE), use_cache=True, logits_to_keep=1).past_key_values
    return cache, ids
