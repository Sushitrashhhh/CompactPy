from .attention import AttentionAwareCompressor
from .dedup import DeduplicationEngine
from .semantic import SemanticCompressor

__all__ = [
	"AttentionAwareCompressor",
	"DeduplicationEngine",
	"LLMLingua2Compressor",
	"SemanticCompressor",
]


def __getattr__(name):
	# Optional extra ([lingua]); imported lazily so the core install never needs it.
	if name == "LLMLingua2Compressor":
		from .lingua import LLMLingua2Compressor

		return LLMLingua2Compressor
	raise AttributeError(name)
