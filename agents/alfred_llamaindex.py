"""
Agente Alfred basato su LlamaIndex AgentWorkflow per Agentic RAG.

Implementa un sistema RAG agentico seguendo la Unit 2.2 di LlamaIndex con:
- VectorStoreIndex usando ChromaVectorStore per persistenza locale
- QueryEngineTool per interrogare l'indice dei contratti
- AgentWorkflow con step basati su eventi
- Due step: Retrieval e Response Generation
- Eventi personalizzati per trasportare dati tra le fasi
"""

import os
from typing import List, Optional, Dict, Any
from pathlib import Path
from dataclasses import dataclass

from dotenv import load_dotenv
from llama_index.core import (
    VectorStoreIndex,
    Settings,
    StorageContext,
    Document,
)
from llama_index.core.workflow import (
    Event,
    StartEvent,
    StopEvent,
    step,
    Workflow,
)
from llama_index.core.tools import QueryEngineTool
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import chromadb
from chromadb.config import Settings as ChromaSettings

from core.document_loader import DocumentLoader


# Carica variabili d'ambiente
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)
else:
    load_dotenv()

# Inizializza HuggingFace Hub se il token è disponibile
# Necessario per modelli di embedding privati o che richiedono accettazione termini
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


@dataclass
class ContractFoundEvent(Event):
    """
    Evento personalizzato emesso quando vengono trovati documenti contrattuali rilevanti.
    
    Trasporta i dati estratti dal retrieval tra gli step del workflow.
    """
    query: str
    retrieved_documents: List[Document]
    context: str
    metadata: Optional[Dict[str, Any]] = None


class ContractRAGWorkflow(Workflow):
    """
    Workflow principale per il sistema Agentic RAG dei contratti.
    
    Coordina gli step di retrieval e generazione risposta attraverso eventi.
    """
    
    def __init__(
        self,
        query_engine_tool: QueryEngineTool,
        llm: Groq,
    ):
        """
        Inizializza il workflow.
        
        Args:
            query_engine_tool: Tool che avvolge il query engine dell'indice.
            llm: Modello LLM per la generazione delle risposte.
        """
        super().__init__()
        self.query_engine_tool = query_engine_tool
        self.llm = llm
        
        # Gli step sono già registrati automaticamente tramite il decorator @step
        # Non è necessario chiamare add_step esplicitamente
    
    @step
    async def _retrieval_step(self, ev: StartEvent) -> ContractFoundEvent:
        """
        Esegue il retrieval dei documenti contrattuali.
        
        Questo step riceve un StartEvent, esegue la ricerca nell'indice vettoriale
        e restituisce un ContractFoundEvent con i documenti recuperati.
        """
        # Estrae la query dall'evento
        query = getattr(ev, "query", None) or str(ev)
        
        # Esegue la query usando il query engine tool
        response = await self.query_engine_tool.acall(query)
        
        # Estrae il testo recuperato dal response
        retrieved_text = str(response) if response else ""
        
        # Crea documenti per rappresentare i risultati recuperati
        retrieved_docs = [
            Document(
                text=retrieved_text,
                metadata={
                    "source": "contract_index",
                    "query": query,
                    "retrieval_timestamp": str(ev),
                },
            )
        ]
        
        # Emette l'evento ContractFoundEvent con i dati recuperati
        return ContractFoundEvent(
            query=query,
            retrieved_documents=retrieved_docs,
            context=retrieved_text,
            metadata={"retrieval_method": "vector_search", "step": "retrieval"},
        )
    
    @step
    async def _response_step(self, ev: ContractFoundEvent) -> StopEvent:
        """
        Genera la risposta finale basandosi sui documenti recuperati.
        
        Questo step riceve un ContractFoundEvent dallo step di retrieval,
        sintetizza una risposta completa usando il LLM e restituisce un StopEvent.
        """
        # Costruisce il prompt per la generazione della risposta
        prompt = f"""Sei Alfred, un assistente specializzato nell'analisi di contratti e documenti legali.

Query dell'utente: {ev.query}

Contesto recuperato dai documenti contrattuali:
{ev.context}

Istruzioni:
- Genera una risposta completa e dettagliata basandoti sul contesto recuperato
- Se il contesto contiene informazioni rilevanti, presentale in modo chiaro e strutturato
- Se il contesto non contiene informazioni sufficienti, indica chiaramente cosa manca
- Fornisci riferimenti specifici quando possibile (es. sezioni, clausole, date)
- Sii preciso e professionale nel linguaggio legale

Risposta:"""
        
        # Genera la risposta usando il LLM
        response = await self.llm.acomplete(prompt)
        response_text = str(response) if response else "Nessuna risposta generata."
        
        # Crea un evento StopEvent con la risposta finale
        metadata = ev.metadata or {}
        metadata.update({"step": "response_generation", "query": ev.query})
        
        return StopEvent(output=response_text, metadata=metadata)
    
    def run(self, query: str) -> str:
        """
        Esegue il workflow completo.
        
        Args:
            query: Query dell'utente da processare.
            
        Returns:
            Risposta finale generata dal workflow.
        """
        # Crea un evento StartEvent con la query
        start_event = StartEvent()
        setattr(start_event, "query", query)
        
        # Esegue il workflow chiamando il metodo della classe base
        result = super().run(start_event)
        
        # Estrae la risposta dall'evento StopEvent finale
        if isinstance(result, StopEvent):
            return result.output if hasattr(result, "output") else str(result)
        return str(result)


class AlfredLlamaIndexAgent:
    """
    Agente Alfred basato su LlamaIndex AgentWorkflow per Agentic RAG.
    
    Gestisce l'indice dei documenti contrattuali e coordina il workflow
    di retrieval e generazione risposta.
    """
    
    def __init__(
        self,
        groq_api_key: Optional[str] = None,
        persist_dir: str = "./chroma_db",
        collection_name: str = "contracts",
    ):
        """
        Inizializza l'agente Alfred LlamaIndex.
        
        Args:
            groq_api_key: Chiave API Groq. Se None, cerca GROQ_API_KEY nell'ambiente.
            persist_dir: Directory per la persistenza di ChromaDB. Default: ./chroma_db
            collection_name: Nome della collection ChromaDB. Default: contracts
        """
        # Configurazione Groq
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        if not self.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY deve essere fornita come parametro o variabile d'ambiente"
            )
        
        # Configurazione LlamaIndex Settings
        Settings.llm = Groq(
            model="llama-3.3-70b-versatile",
            api_key=self.groq_api_key,
            temperature=0.1,
        )
        # Groq non fornisce embeddings, usiamo HuggingFace
        Settings.embed_model = HuggingFaceEmbedding(
            model_name="BAAI/bge-small-en-v1.5",
        )
        
        # Configurazione ChromaDB
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(exist_ok=True)
        self.collection_name = collection_name
        
        # Inizializza ChromaDB client
        chroma_client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        
        # Ottieni o crea la collection
        try:
            chroma_collection = chroma_client.get_or_create_collection(
                name=self.collection_name
            )
        except Exception:
            chroma_collection = chroma_client.create_collection(
                name=self.collection_name
            )
        
        # Crea ChromaVectorStore
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        
        # Crea StorageContext
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        # Crea o carica VectorStoreIndex
        try:
            self.index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store,
                storage_context=storage_context,
            )
        except Exception:
            # Se non esiste, crea un indice vuoto
            self.index = VectorStoreIndex.from_documents(
                documents=[],
                storage_context=storage_context,
            )
        
        # Crea QueryEngine
        self.query_engine = self.index.as_query_engine(
            similarity_top_k=5,
            response_mode="tree_summarize",
        )
        
        # Crea QueryEngineTool che avvolge l'indice
        self.query_engine_tool = QueryEngineTool.from_defaults(
            query_engine=self.query_engine,
            name="contract_index",
            description=(
                "Tool per interrogare l'indice dei contratti. "
                "Usa questo tool per trovare informazioni specifiche nei documenti contrattuali caricati. "
                "Fornisci una query chiara e specifica per ottenere risultati migliori."
            ),
        )
        
        # Crea il workflow
        self.workflow = ContractRAGWorkflow(
            query_engine_tool=self.query_engine_tool,
            llm=Settings.llm,
        )
    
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
        # Carica i documenti usando DocumentLoader
        loader = DocumentLoader()
        documents = loader.load_documents_sync(
            file_path=file_path,
            directory_path=directory_path,
        )
        
        # Aggiungi i documenti all'indice
        for doc in documents:
            self.index.insert(doc)
        
        print(f"Aggiunti {len(documents)} documenti all'indice.")
    
    async def query(self, query: str) -> str:
        """
        Esegue una query attraverso il workflow Agentic RAG.
        
        Args:
            query: Query dell'utente da processare.
            
        Returns:
            Risposta generata dal workflow.
        """
        result = await self.workflow.arun(query)
        return result
    
    def query_sync(self, query: str) -> str:
        """
        Versione sincrona di query.
        
        Args:
            query: Query dell'utente da processare.
            
        Returns:
            Risposta generata dal workflow.
        """
        result = self.workflow.run(query)
        return result


def create_alfred_llamaindex_agent(
    groq_api_key: Optional[str] = None,
    persist_dir: str = "./chroma_db",
    collection_name: str = "contracts",
) -> AlfredLlamaIndexAgent:
    """
    Factory function per creare un'istanza di AlfredLlamaIndexAgent.
    
    Args:
        groq_api_key: Chiave API Groq. Se None, usa GROQ_API_KEY dall'ambiente.
        persist_dir: Directory per la persistenza ChromaDB.
        collection_name: Nome della collection ChromaDB.
        
    Returns:
        Istanza configurata di AlfredLlamaIndexAgent.
    """
    return AlfredLlamaIndexAgent(
        groq_api_key=groq_api_key,
        persist_dir=persist_dir,
        collection_name=collection_name,
    )
