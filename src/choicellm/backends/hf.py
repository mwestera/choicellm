"""Local Huggingface transformers backend (requires the 'local' extra: torch + transformers)."""
import copy
import functools
import logging

import torch
import transformers

from .base import combine_label_probs, needs_space, plan_label_tokens

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class TransformersBackend:
    """
    Local Huggingface causal LM (base or chat). Reads the model's logits directly to obtain the
    probability of each multiple-choice label -- no sampling, so results are deterministic.

    The label tokens are anticipated per prompt (see base.plan_label_tokens): e.g. for a base model
    continuing 'Rating:', Llama-3 would emit ' A' as one token but ' 3' as ' ' + '3', in which case
    the ' ' is appended to the prompt and '3' is scored. Single-token labels thus take one forward
    pass per item; multi-token labels take one more per distinct label prefix.
    """

    CONTEXT_CHARS = 200   # how much of the prompt's tail to use when anticipating the label tokenization

    def __init__(self, model_name, labels, prompt_start_for_cache=None, dtype=None):
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_name, clean_up_tokenization_spaces=False)
        self.labels = [l.strip() for l in labels]
        self.model = load_causal_lm(model_name, dtype=dtype)
        self.model.eval()
        self.cache, self.cache_ids = (None, [])
        if prompt_start_for_cache:
            self.cache, self.cache_ids = create_cache(self.model, self.tokenizer, prompt_start_for_cache)
        self._last_plan = None

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def probs(self, prompt) -> list[float]:
        text, prompt_ids = render(self.tokenizer, prompt)
        suffix, labels_tokenized = plan_label_tokens(
            self.encode, text[-self.CONTEXT_CHARS:], self.labels, space=needs_space(prompt))
        self._log_plan(suffix, labels_tokenized)
        ids = prompt_ids + suffix
        return combine_label_probs(
            labels_tokenized, lambda prefix, candidates: self.next_token_probs(ids + list(prefix), candidates))

    @torch.no_grad()
    def next_token_probs(self, ids: list[int], candidates: list[int]) -> dict[int, float]:
        """One forward pass: the next-token distribution after `ids`, softmaxed over the candidate tokens only."""
        past, n_cached = None, 0
        if self.cache is not None:
            n_cached = _common_prefix_length(self.cache_ids, ids[:-1])   # at least one token must be fed
            if n_cached < len(self.cache_ids):
                _warn_once_hf('Note: the cached prompt start is not an exact token-prefix of the prompt; '
                              'using only the matching part of the cache.')
            if n_cached > 0:
                past = copy.deepcopy(self.cache)
                if n_cached < len(self.cache_ids):
                    past.crop(n_cached - len(self.cache_ids))   # negative = drop that many tokens (transformers >= 5 needs this form)
        output = self.model(
            input_ids=torch.tensor([ids[n_cached:]], device=DEVICE),
            attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=DEVICE),
            past_key_values=past,
            use_cache=past is not None,
        )
        unique = list(set(candidates))
        probs = torch.softmax(output.logits[0, -1, unique].float(), dim=-1).tolist()
        return dict(zip(unique, probs))

    def _log_plan(self, suffix, labels_tokenized):
        plan = (tuple(suffix), tuple(map(tuple, labels_tokenized)))
        if plan != self._last_plan:
            self._last_plan = plan
            show = self.tokenizer.convert_ids_to_tokens
            message = f'Label tokens {[show(t) for t in labels_tokenized]}'
            if suffix:
                message += f', after appending {show(suffix)} to the prompt'
            logging.info(message + '.')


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


@functools.cache
def _warn_once_hf(message):
    logging.info(message)


def load_causal_lm(model_name, dtype=None):
    """
    Load a causal LM, placing it on the available device. Quantized models (e.g. bitsandbytes 4/8-bit)
    must not be moved with `.to(...)`, so we let accelerate place them via device_map instead.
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
    is_quantized = getattr(config, 'quantization_config', None) is not None

    kwargs = {}
    if dtype:   # e.g. 'auto', 'float32', 'float16', 'bfloat16'
        # transformers >= 4.56 calls this `dtype` (and deprecates `torch_dtype`)
        new_name = tuple(int(x) for x in transformers.__version__.split('.')[:2]) >= (4, 56)
        kwargs['dtype' if new_name else 'torch_dtype'] = dtype

    if is_quantized:
        return transformers.AutoModelForCausalLM.from_pretrained(model_name, device_map='auto', **kwargs)
    return transformers.AutoModelForCausalLM.from_pretrained(model_name, **kwargs).to(DEVICE)


def create_cache(model, tokenizer, common_start) -> tuple["transformers.DynamicCache", list[int]]:
    """KV cache for the prompt start shared by all items, and the token ids it covers."""
    if isinstance(common_start, str):
        ids = tokenizer(common_start)['input_ids']
    else:   # the examples so far, without a generation prompt (the next turn is the user's)
        text = tokenizer.apply_chat_template(common_start, add_generation_prompt=False, tokenize=False, enable_thinking=False)
        ids = tokenizer.encode(text, add_special_tokens=False)
    with torch.no_grad():
        cache = model(input_ids=torch.tensor([ids], device=DEVICE), use_cache=True).past_key_values
    return cache, ids
