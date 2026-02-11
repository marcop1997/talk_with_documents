"""
Modulo agents per il sistema Talk with Documents.
"""

from .alfred_smol import AlfredAgent
from .alfred_llamaindex import AlfredLlamaIndexAgent, create_alfred_llamaindex_agent
from .alfred_langgraph import AlfredLangGraphAgent, create_alfred_langgraph_agent

__all__ = [
    "AlfredAgent",
    "AlfredLlamaIndexAgent",
    "create_alfred_llamaindex_agent",
    "AlfredLangGraphAgent",
    "create_alfred_langgraph_agent",
]
