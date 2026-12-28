"""Reusable KrishokAI source modules with lazy imports."""

from importlib import import_module


__all__ = [
    "CorpusDoc",
    "GraphAwareHybridRetriever",
    "ParallelDialectMemory",
    "clean_bn",
    "lexical_overlap",
    "load_dialect_pairs",
    "normalize_rows",
    "resolve_hf_snapshot",
]


_MODULE_MAP = {
    "CorpusDoc": ".retrieval",
    "GraphAwareHybridRetriever": ".retrieval",
    "ParallelDialectMemory": ".dialect_memory",
    "clean_bn": ".text",
    "lexical_overlap": ".text",
    "load_dialect_pairs": ".text",
    "normalize_rows": ".retrieval",
    "resolve_hf_snapshot": ".model_paths",
}


def __getattr__(name: str):
    module_name = _MODULE_MAP.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module = import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
