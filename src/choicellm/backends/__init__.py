"""Backend selection. Heavy dependencies are imported lazily so the pure core stays importable."""
from .base import Backend, ItemTooLarge, Prompt, probs_iter, softmax


def make_backend(model_name, labels, *, use_api=False, base_url=None, api_key=None, tokenizer_name=None,
                 prompt_starts_for_cache=None, dtype=None, batch_size=None, check=False, skip_oom=False) -> Backend:
    """Construct the appropriate backend, with a helpful message if its optional extra is missing."""
    if use_api or base_url:
        try:
            from .openai import OpenAICompatibleBackend
        except ImportError as e:
            raise SystemExit(
                "The OpenAI-compatible backend needs the 'openai' extra: pip install 'choicellm[openai]'"
            ) from e
        return OpenAICompatibleBackend(
            model_name, labels, base_url=base_url, api_key=api_key, tokenizer_name=tokenizer_name,
            batch_size=batch_size, check=check, prompt_starts_for_cache=prompt_starts_for_cache, skip_oom=skip_oom,
        )

    try:
        from .hf import TransformersBackend
    except ImportError as e:
        raise SystemExit(
            "Local (transformers) models need the 'local' extra: pip install 'choicellm[local]'"
        ) from e
    return TransformersBackend(
        model_name, labels, prompt_starts_for_cache=prompt_starts_for_cache, dtype=dtype, batch_size=batch_size or 8,
        skip_oom=skip_oom,
    )
