"""
Modulo core per il sistema Talk with Documents.
"""

from .document_loader import DocumentLoader
from .tools import contract_analyzer, summary_generator, metadata_extractor

# Importa le funzioni di loader se disponibili
try:
    from .loader import create_huggingface_embedding, get_hf_token
    __all__ = [
        "DocumentLoader",
        "contract_analyzer",
        "summary_generator",
        "metadata_extractor",
        "create_huggingface_embedding",
        "get_hf_token",
    ]
except ImportError:
    __all__ = [
        "DocumentLoader",
        "contract_analyzer",
        "summary_generator",
        "metadata_extractor",
    ]
