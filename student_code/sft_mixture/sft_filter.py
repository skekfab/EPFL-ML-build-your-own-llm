from functools import lru_cache
from nanochat.tokenizer import get_tokenizer

MAX_TOKENS = 1024 + 1


@lru_cache(maxsize=1)
def _get_tokenizer():
    return get_tokenizer()


def max_sequence_length(document: dict, _record) -> bool:
    """
    chat_sft.py::224 truncates examples if they are too long for the max sequence length. We do not want this to happen, so
    we filter out all examples, which are too long for our case.
    """
    ids, _ = _get_tokenizer().render_conversation(document, max_tokens=MAX_TOKENS+1)
    return len(ids) <= MAX_TOKENS
