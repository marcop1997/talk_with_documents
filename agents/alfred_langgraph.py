"""
Agente Alfred basato su LangGraph per workflow ciclico con auto-correzione.

Implementa un sistema RAG con loop di validazione che:
- Cerca informazioni nei documenti contrattuali
- Valida la completezza delle informazioni estratte
- Auto-corregge la query se mancano informazioni critiche
- Usa ChatGroq per bassa latenza nel ciclo di validazione
"""

import os
from typing import TypedDict, List, Optional, Literal, Annotated
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from core.document_loader import DocumentLoader
from agents.alfred_llamaindex import AlfredLlamaIndexAgent


# Carica variabili d'ambiente
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)
else:
    load_dotenv()

# Inizializza HuggingFace Hub se il token è disponibile
try:
    from huggingface_hub import login
    import warnings
    warnings.filterwarnings("ignore", message=".*HF_TOKEN.*")
    
    if os.getenv("HF_TOKEN"):
        login(token=os.getenv("HF_TOKEN"), add_to_git_credential=False)
except ImportError:
    pass
except Exception:
    pass


class AgentState(TypedDict):
    """
    Stato del workflow LangGraph.
    
    Contiene tutte le informazioni necessarie per il ciclo di ricerca e validazione.
    """
    # Query originale dell'utente
    original_query: str
    
    # Query corrente (può essere migliorata durante il loop)
    current_query: str
    
    # Documenti recuperati dalla ricerca
    retrieved_documents: Annotated[List[str], add_messages]
    
    # Risposta estratta dai documenti
    extracted_info: str
    
    # Flag di validazione: True se le informazioni sono complete, False altrimenti
    is_valid: bool
    
    # Messaggi di validazione (cosa manca o cosa è stato trovato)
    validation_feedback: str
    
    # Contatore di iterazioni per evitare loop infiniti
    iteration_count: int
    
    # Messaggi della conversazione per il LLM
    messages: Annotated[List, add_messages]


class ContractSearchNode:
    """
    Nodo di ricerca che interroga i documenti contrattuali.
    
    Questo nodo esegue la ricerca nell'indice vettoriale basandosi sulla query corrente
    e aggiorna lo stato con i documenti recuperati.
    """
    
    def __init__(self, query_engine):
        """
        Inizializza il nodo di ricerca.
        
        Args:
            query_engine: Query engine per interrogare l'indice dei contratti.
        """
        self.query_engine = query_engine
    
    def search(self, state: AgentState) -> AgentState:
        """
        Esegue la ricerca nei documenti contrattuali.
        
        Args:
            state: Stato corrente del workflow.
            
        Returns:
            Stato aggiornato con i documenti recuperati.
        """
        query = state.get("current_query", state.get("original_query", ""))
        
        # Esegue la query usando il query engine
        response = self.query_engine.query(query)
        
        # Estrae il testo della risposta
        retrieved_text = str(response) if response else ""
        
        # Incrementa il contatore di iterazioni
        iteration_count = state.get("iteration_count", 0) + 1
        
        # Aggiorna lo stato con i documenti recuperati
        updated_state = {
            **state,
            "retrieved_documents": [retrieved_text],
            "extracted_info": retrieved_text,
            "iteration_count": iteration_count,
            "messages": state.get("messages", []) + [
                HumanMessage(content=f"Query di ricerca (iterazione {iteration_count}): {query}"),
                AIMessage(content=f"Informazioni recuperate:\n{retrieved_text}"),
            ],
        }
        
        return updated_state


class ContractValidatorNode:
    """
    Nodo di validazione che controlla se le informazioni estratte sono complete.
    
    Questo nodo usa un LLM per verificare se tutte le informazioni richieste
    sono presenti nella risposta estratta, con particolare attenzione a elementi
    critici come date di scadenza, importi, parti contraenti, ecc.
    """
    
    def __init__(self, llm: ChatGroq):
        """
        Inizializza il nodo di validazione.
        
        Args:
            llm: Modello LLM ChatGroq per la validazione.
        """
        self.llm = llm
    
    def validate(self, state: AgentState) -> AgentState:
        """
        Valida la completezza delle informazioni estratte.
        
        Args:
            state: Stato corrente del workflow.
            
        Returns:
            Stato aggiornato con il risultato della validazione.
        """
        original_query = state.get("original_query", "")
        extracted_info = state.get("extracted_info", "")
        
        # Costruisce il prompt di validazione
        validation_prompt = f"""Sei un validatore esperto di contratti e documenti legali.

Query originale dell'utente: {original_query}

Informazioni estratte dai documenti:
{extracted_info}

Compito:
1. Verifica se tutte le informazioni richieste nella query originale sono presenti
2. Controlla elementi critici come:
   - Date di scadenza o scadenze
   - Importi e termini di pagamento
   - Parti contraenti
   - Obblighi e diritti
   - Condizioni specifiche menzionate nella query
3. Identifica cosa manca (se qualcosa manca)

Rispondi SOLO in formato JSON con questa struttura:
{{
    "is_complete": true/false,
    "missing_info": ["lista di informazioni mancanti"],
    "feedback": "messaggio di feedback dettagliato",
    "suggested_query_improvement": "suggerimento per migliorare la query se mancano informazioni"
}}

Se is_complete è false, fornisci un suggested_query_improvement che aiuti a trovare le informazioni mancanti."""

        # Chiama il LLM per la validazione
        messages = [
            SystemMessage(content="Sei un validatore esperto. Rispondi sempre in formato JSON valido."),
            HumanMessage(content=validation_prompt),
        ]
        
        response = self.llm.invoke(messages)
        validation_result = response.content if hasattr(response, "content") else str(response)
        
        # Parse del risultato (semplificato - in produzione usare JSON parser robusto)
        import json
        try:
            # Estrae JSON dal testo se presente
            if "{" in validation_result:
                json_start = validation_result.find("{")
                json_end = validation_result.rfind("}") + 1
                json_str = validation_result[json_start:json_end]
                parsed = json.loads(json_str)
            else:
                parsed = {"is_complete": False, "missing_info": [], "feedback": validation_result, "suggested_query_improvement": ""}
        except:
            # Fallback se il parsing fallisce
            parsed = {
                "is_complete": "true" in validation_result.lower() or "complete" in validation_result.lower(),
                "missing_info": [],
                "feedback": validation_result,
                "suggested_query_improvement": original_query,
            }
        
        is_valid = parsed.get("is_complete", False)
        feedback = parsed.get("feedback", validation_result)
        suggested_query = parsed.get("suggested_query_improvement", original_query)
        
        # Aggiorna lo stato con il risultato della validazione
        # Se la validazione fallisce, aggiorna la query corrente con il suggerimento
        current_query = suggested_query if not is_valid else state.get("current_query", original_query)
        
        updated_state = {
            **state,
            "is_valid": is_valid,
            "validation_feedback": feedback,
            "current_query": current_query,
            "messages": state.get("messages", []) + [
                HumanMessage(content="Valida le informazioni estratte"),
                AIMessage(
                    content=f"Validazione: {'✓ Complete' if is_valid else '✗ Incomplete'}\n{feedback}"
                    + (f"\n\nQuery migliorata per la prossima ricerca: {suggested_query}" if not is_valid else "")
                ),
            ],
        }
        
        return updated_state


def should_continue(state: AgentState) -> Literal["search", "end"]:
    """
    Conditional edge che decide se continuare il loop o terminare.
    
    Args:
        state: Stato corrente del workflow.
        
    Returns:
        "search" se la validazione è fallita e ci sono ancora iterazioni disponibili,
        "end" se la validazione è passata o si è raggiunto il limite di iterazioni.
    """
    is_valid = state.get("is_valid", False)
    iteration_count = state.get("iteration_count", 0)
    max_iterations = 5  # Limite massimo di iterazioni per evitare loop infiniti
    
    if is_valid:
        return "end"
    
    if iteration_count >= max_iterations:
        return "end"
    
    return "search"


class AlfredLangGraphAgent:
    """
    Agente Alfred basato su LangGraph per workflow ciclico con auto-correzione.
    
    Gestisce un ciclo di ricerca-validazione che si auto-corregge se le informazioni
    estratte non sono complete.
    """
    
    def __init__(
        self,
        groq_api_key: Optional[str] = None,
        persist_dir: str = "./chroma_db",
        collection_name: str = "contracts",
    ):
        """
        Inizializza l'agente Alfred LangGraph.
        
        Args:
            groq_api_key: Chiave API Groq. Se None, cerca GROQ_API_KEY nell'ambiente.
            persist_dir: Directory per la persistenza ChromaDB. Default: ./chroma_db
            collection_name: Nome della collection ChromaDB. Default: contracts
        """
        # Configurazione Groq
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        if not self.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY deve essere fornita come parametro o variabile d'ambiente"
            )
        
        # Inizializza ChatGroq per bassa latenza
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            groq_api_key=self.groq_api_key,
            temperature=0.1,
        )
        
        # Usa l'agente LlamaIndex esistente per il query engine
        # Questo permette di riutilizzare l'indice già configurato
        # Nota: Non usiamo il workflow LlamaIndex, solo il query engine
        self.llamaindex_agent = AlfredLlamaIndexAgent(
            groq_api_key=self.groq_api_key,
            persist_dir=persist_dir,
            collection_name=collection_name,
        )
        
        # Crea i nodi del workflow usando il query engine dell'agente LlamaIndex
        self.search_node = ContractSearchNode(self.llamaindex_agent.query_engine)
        self.validator_node = ContractValidatorNode(self.llm)
        
        # Costruisce il grafo LangGraph
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        """
        Costruisce il grafo del workflow LangGraph.
        
        Returns:
            StateGraph configurato con nodi e archi condizionali.
        """
        # Crea il grafo
        workflow = StateGraph(AgentState)
        
        # Aggiungi i nodi
        workflow.add_node("search", self.search_node.search)
        workflow.add_node("validator", self.validator_node.validate)
        
        # Definisci il flusso iniziale: start -> search
        workflow.set_entry_point("search")
        
        # Aggiungi l'arco: search -> validator
        workflow.add_edge("search", "validator")
        
        # Aggiungi conditional edge: validator -> search (se fallisce) o END (se passa)
        workflow.add_conditional_edges(
            "validator",
            should_continue,
            {
                "search": "search",  # Loop back se la validazione fallisce
                "end": END,  # Termina se la validazione passa
            },
        )
        
        # Compila il grafo
        return workflow.compile()
    
    def add_documents(
        self,
        file_path: Optional[str] = None,
        directory_path: Optional[str] = None,
    ) -> None:
        """
        Aggiunge documenti all'indice.
        
        Args:
            file_path: Percorso a un singolo file PDF da aggiungere.
            directory_path: Percorso a una directory contenente PDF da aggiungere.
        """
        self.llamaindex_agent.add_documents(
            file_path=file_path,
            directory_path=directory_path,
        )
    
    def query(self, query: str) -> dict:
        """
        Esegue una query attraverso il workflow ciclico.
        
        Args:
            query: Query dell'utente da processare.
            
        Returns:
            Dizionario con lo stato finale contenente la risposta e i metadati.
        """
        # Inizializza lo stato iniziale
        initial_state: AgentState = {
            "original_query": query,
            "current_query": query,
            "retrieved_documents": [],
            "extracted_info": "",
            "is_valid": False,
            "validation_feedback": "",
            "iteration_count": 0,
            "messages": [
                SystemMessage(content="Sei Alfred, un assistente esperto nell'analisi di contratti."),
                HumanMessage(content=f"Query: {query}"),
            ],
        }
        
        # Esegue il workflow
        final_state = self.workflow.invoke(initial_state)
        
        return final_state
    
    async def aquery(self, query: str) -> dict:
        """
        Versione asincrona di query.
        
        Args:
            query: Query dell'utente da processare.
            
        Returns:
            Dizionario con lo stato finale contenente la risposta e i metadati.
        """
        initial_state: AgentState = {
            "original_query": query,
            "current_query": query,
            "retrieved_documents": [],
            "extracted_info": "",
            "is_valid": False,
            "validation_feedback": "",
            "iteration_count": 0,
            "messages": [
                SystemMessage(content="Sei Alfred, un assistente esperto nell'analisi di contratti."),
                HumanMessage(content=f"Query: {query}"),
            ],
        }
        
        final_state = await self.workflow.ainvoke(initial_state)
        return final_state
    
    def get_final_response(self, state: dict) -> str:
        """
        Estrae la risposta finale dallo stato.
        
        Args:
            state: Stato finale del workflow.
            
        Returns:
            Risposta finale formattata.
        """
        extracted_info = state.get("extracted_info", "")
        is_valid = state.get("is_valid", False)
        validation_feedback = state.get("validation_feedback", "")
        iteration_count = state.get("iteration_count", 0)
        
        if is_valid:
            return f"{extracted_info}\n\n✓ Validazione completata con successo dopo {iteration_count} iterazioni."
        else:
            return f"{extracted_info}\n\n⚠ Validazione: {validation_feedback}\n(Processo terminato dopo {iteration_count} iterazioni)"


def create_alfred_langgraph_agent(
    groq_api_key: Optional[str] = None,
    persist_dir: str = "./chroma_db",
    collection_name: str = "contracts",
) -> AlfredLangGraphAgent:
    """
    Factory function per creare un'istanza di AlfredLangGraphAgent.
    
    Args:
        groq_api_key: Chiave API Groq. Se None, usa GROQ_API_KEY dall'ambiente.
        persist_dir: Directory per la persistenza ChromaDB.
        collection_name: Nome della collection ChromaDB.
        
    Returns:
        Istanza configurata di AlfredLangGraphAgent.
    """
    return AlfredLangGraphAgent(
        groq_api_key=groq_api_key,
        persist_dir=persist_dir,
        collection_name=collection_name,
    )
