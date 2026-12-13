from pathlib import Path

from model2vec import StaticModel

from student_code.pretraining_experiments.filters.embedding_filter import EmbeddingFilter

_MODEL_ID = "minishlab/blink-8M"
_ROOT = Path(__file__).parent.parent.parent.parent
_GOLD_EXAMPLES = _ROOT / "student_data" / "gold_examples"

_model = StaticModel.from_pretrained(_MODEL_ID)

fineweb_filter = EmbeddingFilter(
    threshold=0.347,
    k=5,
    gold_examples=_GOLD_EXAMPLES / "gold_examples__fineweb.json",
    embedding_model=_model,
)

finemath_filter = EmbeddingFilter(
    threshold=0.579,
    k=5,
    gold_examples=_GOLD_EXAMPLES / "gold_examples__finemath.json",
    embedding_model=_model,
)

codeparrot_filter = EmbeddingFilter(
    threshold=0.497,
    k=5,
    gold_examples=_GOLD_EXAMPLES / "gold_examples__codeparrot.json",
    embedding_model=_model,
)
