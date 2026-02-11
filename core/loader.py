"""
Modulo per la configurazione degli embeddings con supporto HuggingFace.

Gestisce l'inizializzazione di HuggingFaceEmbedding con supporto per token HF_TOKEN
per modelli privati o che richiedono accettazione dei termini.
"""

import os
from typing import Optional
from pathlib import Path
from dotenv import load_dotenv

# Carica variabili d'ambiente
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)
else:
    load_dotenv()

# Inizializza HuggingFace Hub se il token è disponibile
try:
    from huggingface_hub import login
    
    hf_token = os.getenv("HF_TOKEN")
    if hf_token:
        import warnings
        warnings.filterwarnings("ignore", message=".*HF_TOKEN.*")
        login(token=hf_token, add_to_git_credential=False)
except ImportError:
    pass
except Exception:
    pass


def create_huggingface_embedding(
    model_name: str = "BAAI/bge-small-en-v1.5",
    hf_token: Optional[str] = None,
    **kwargs
):
    """
    Crea un'istanza di HuggingFaceEmbedding configurata con il token.
    
    Questo è utile per modelli privati o che richiedono accettazione dei termini
    (come alcuni modelli BGE). Il token viene passato esplicitamente o recuperato
    dalle variabili d'ambiente.
    
    Args:
        model_name: Nome del modello HuggingFace da usare. Default: BAAI/bge-small-en-v1.5
        hf_token: Token HuggingFace. Se None, cerca HF_TOKEN nell'ambiente.
        **kwargs: Argomenti aggiuntivi da passare a HuggingFaceEmbedding.
        
    Returns:
        Istanza di HuggingFaceEmbedding configurata.
        
    Example:
        >>> from core.loader import create_huggingface_embedding
        >>> embed_model = create_huggingface_embedding(
        ...     model_name="BAAI/bge-large-en-v1.5",
        ...     device="cuda"
        ... )
    """
    try:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        
        # Recupera il token se non fornito
        token = hf_token or os.getenv("HF_TOKEN")
        
        # Crea l'embedding model con il token
        embed_model = HuggingFaceEmbedding(
            model_name=model_name,
            token=token,  # Passa il token esplicitamente
            **kwargs
        )
        
        return embed_model
    except ImportError:
        raise ImportError(
            "llama-index-embeddings-huggingface non installato. "
            "Installa con: pip install llama-index-embeddings-huggingface"
        )
    except Exception as e:
        raise RuntimeError(f"Errore nella creazione di HuggingFaceEmbedding: {e}")


def get_hf_token() -> Optional[str]:
    """
    Recupera il token HuggingFace dalle variabili d'ambiente.
    
    Returns:
        Token HuggingFace se disponibile, None altrimenti.
    """
    return os.getenv("HF_TOKEN")
