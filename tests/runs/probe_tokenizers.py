"""Show how different model tokenizers handle the choice labels -- no model weights or torch needed.

For each tokenizer this reports:
  1. the plan choicellm makes for each label set (base.plan_label_tokens): for a plain-text prompt
     ending in ':', is ' 3' a single token, or is ' ' appended to the prompt and '3' scored? And for a
     chat answer, how do the bare labels tokenize? And how many forward passes (or API requests) per item
     that takes: one per token-prefix the labels need (see base.label_logprobs);
  2. in context, for a plain-text (base model) prompt: how 'prompt + " 3"' actually tokenizes at the
     boundary -- the space may merge with the label, be a separate token, or merge with the prompt;
  3. in context, for a chat prompt: what the assistant turn looks like when the answer is '3'
     (does it start with '3' or ' 3'? is there a <think></think> block before it?).

Usage (from the repo root, in a venv with `transformers sentencepiece protobuf tiktoken` installed):
    python tests/runs/probe_tokenizers.py > tests/runs/tokenizers.md
    python tests/runs/probe_tokenizers.py Qwen/Qwen3-0.6B some/other-model
"""
import sys

from choicellm import templates
from choicellm.backends.base import label_prefixes, plan_label_tokens
from choicellm.templates import PromptTemplate

# Ungated repos with a variety of tokenizer families (gated originals are replaced by unsloth mirrors).
TOKENIZERS = [
    'Qwen/Qwen2.5-0.5B',                      # Qwen2 BPE: digits always split, separate from a preceding space
    'Qwen/Qwen3-0.6B',                        # same vocab, chat template with <think> blocks
    'unsloth/Llama-3.2-1B-Instruct',          # tiktoken-style BPE: numbers in chunks of up to 3 digits
    'HuggingFaceTB/SmolLM2-360M-Instruct',    # GPT-2 style BPE
    'unsloth/gemma-3-1b-it',                  # sentencepiece, 262k vocab
    'unsloth/mistral-7b-instruct-v0.3',       # sentencepiece (Llama-2 style, '▁' prefix)
    'microsoft/Phi-4-mini-instruct',          # o200k-based
    'allenai/OLMo-2-0425-1B-Instruct',        # cl100k-based
    'tiktoken:gpt-4o',                        # genuine OpenAI tokenizer, via tiktoken
]

LABEL_SETS = {
    'scale 1-5': [str(i) for i in range(1, 6)],
    'scale 1-10': [str(i) for i in range(1, 11)],
    'scale 0-100 step 25': ['0', '25', '50', '75', '100'],
    'letters A-D': ['A', 'B', 'C', 'D'],
    'sentiment -1..1': ['-1', '0', '1'],
    'category names': ['concrete', 'neutral', 'abstract'],
    'multi-word': ['very concrete', 'intangible', 'in-between'],
}


class Tok:
    """Minimal common interface over HF tokenizers and tiktoken."""

    def __init__(self, name):
        self.name = name
        if name.startswith('tiktoken:'):
            import tiktoken
            self.enc = tiktoken.encoding_for_model(name.split(':', 1)[1])
            self.hf = None
        else:
            import transformers
            self.hf = transformers.AutoTokenizer.from_pretrained(name)

    def encode(self, s):
        return self.hf.encode(s, add_special_tokens=False) if self.hf else self.enc.encode(s)

    def pieces(self, ids):
        """Raw token pieces, with the tokenizer's space/newline markers shown as ' ' and '\\n'
        (decoding single tokens instead would hide sentencepiece's leading '▁')."""
        if self.hf:
            return [p.replace('Ġ', ' ').replace('▁', ' ').replace('Ċ', '\n') for p in self.hf.convert_ids_to_tokens(ids)]
        return [self.enc.decode([i]) for i in ids]

    def decode(self, ids):
        return ''.join(self.pieces(ids))

    def show(self, ids):
        return ' '.join(repr(p) for p in self.pieces(ids))


def probe(name):
    print(f'\n## `{name}`\n')
    try:
        tok = Tok(name)
    except Exception as e:  # gated, offline, missing sentencepiece, ...
        print(f'_Could not load: {type(e).__name__}: {str(e)[:200]}_')
        return

    print('### Label plans\n')
    print('| labels | plain-text: appended to prompt | plain-text: label tokens | chat: label tokens |')
    print('|---|---|---|---|')
    for set_name, labels in LABEL_SETS.items():
        cells = []
        for context, space in (('Rating (on scale 1-5):', True), ('\n', False)):
            suffix, tokenized = plan_label_tokens(tok.encode, context, labels, space)
            n = len(label_prefixes(tuple(tuple(t) for t in tokenized)))
            ok = '1 pass' if n == 1 else f'**{n} passes**'
            if space:
                cells.append(repr(tok.decode(suffix)) if suffix else '—')
            cells.append(f'{" · ".join(tok.show(t) for t in tokenized)} ({ok})')
        print(f'| {set_name} | {" | ".join(cells)} |')

    print('\n### Plain-text prompt: tokenization at the prompt/answer boundary\n')
    print('If the last token of `prompt + answer` is not just the answer, the HF backend\'s '
          '"prompt tokens + label tokens" may differ from what the model saw in training.\n')
    print('| template | answer | tail of prompt+answer tokens | prompt tokens are a prefix? |')
    print('|---|---|---|---|')
    for tname in ('SCALAR', 'CATEGORICAL', 'COMPARATIVE'):
        t = PromptTemplate.from_dict(getattr(templates, f'TEMPLATE_{tname}'))
        prompt = t.format(*['bat'] * getattr(t, 'n_choices', 1))   # extra args are ignored by str.format
        p_ids = tok.encode(prompt)
        for answer in (t.labels_for_logits[0], ' ' + t.labels_for_logits[0]):
            full = tok.encode(prompt + answer)
            is_prefix = full[:len(p_ids)] == p_ids
            print(f'| {tname.lower()} | {answer!r} | {tok.show(full[-4:])} | {"yes" if is_prefix else "**NO**"} |')

    if tok.hf is None or not tok.hf.chat_template:
        return
    print('\n### Chat prompt: how an answer "3" / "B" is rendered in the assistant turn\n')
    for tname, answer in (('SCALAR_CHAT', '3'), ('COMPARATIVE_CHAT', 'B')):
        t = PromptTemplate.from_dict(getattr(templates, f'TEMPLATE_{tname}'))
        messages = t.format(*(['bat'] * getattr(t, 'n_choices', 1)))
        try:
            gen_prompt = tok.hf.apply_chat_template(messages, add_generation_prompt=True, tokenize=False,
                                                     enable_thinking=False)
            with_answer = tok.hf.apply_chat_template(messages + [{'role': 'assistant', 'content': answer}],
                                                     tokenize=False, enable_thinking=False)
        except Exception as e:  # e.g. templates that reject a system role
            print(f'- {tname.lower()}: _chat template error: {type(e).__name__}: {str(e)[:150]}_')
            continue
        gp_ids, wa_ids = tok.encode(gen_prompt), tok.encode(with_answer)
        consistent = wa_ids[:len(gp_ids)] == gp_ids
        print(f'- {tname.lower()}: generation prompt ends with `{gen_prompt[-40:]!r}`')
        print(f'  - answer tokens after it: {tok.show(wa_ids[len(gp_ids):len(gp_ids) + 4])}'
              f'{"" if consistent else "  — **training-time rendering differs from generation prompt**"}')


def main():
    names = sys.argv[1:] or TOKENIZERS
    print('# How tokenizers handle choicellm labels\n')
    print('Generated by `tests/runs/probe_tokenizers.py`. Tokens are shown as quoted strings, '
          'separated by spaces; label sets are separated by `·`.')
    for name in names:
        probe(name)


if __name__ == '__main__':
    main()
