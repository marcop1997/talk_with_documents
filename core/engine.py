"""
Engine per la Knowledge Base usando LlamaIndex con VectorStoreIndex persistente.

Gestisce il caricamento e l'indicizzazione dei documenti PDF dalla cartella data/
e fornisce un'interfaccia per interrogare la knowledge base.
"""

import os
from typing import List, Optional
from pathlib import Path

from dotenv import load_dotenv
from llama_index.core import (
    VectorStoreIndex,
    Settings,
    StorageContext,
    Document,
    load_index_from_storage,
)
from llama_index.core.vector_stores import MetadataFilter, MetadataFilters, FilterOperator
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import chromadb
from chromadb.config import Settings as ChromaSettings

from core.document_loader import DocumentLoader

# Carica variabili d'ambiente
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path, override=True)
else:
    load_dotenv(override=True)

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


class KnowledgeBaseEngine:
    """
    Engine per la Knowledge Base con VectorStoreIndex persistente.
    
    Gestisce l'indicizzazione dei documenti PDF e fornisce metodi per
    interrogare la knowledge base. La persistenza permette di mantenere
    la memoria a lungo termine tra le sessioni.
    """
    
    def __init__(
        self,
        data_dir: str = "./data",
        persist_dir: str = "./chroma_db",
        collection_name: str = "knowledge_base",
        groq_api_key: Optional[str] = None,
    ):
        """
        Inizializza il KnowledgeBaseEngine.
        
        Args:
            data_dir: Directory contenente i PDF da indicizzare. Default: ./data
            persist_dir: Directory per la persistenza dell'indice. Default: ./chroma_db
            collection_name: Nome della collection ChromaDB. Default: knowledge_base
            groq_api_key: Chiave API Groq. Se None, cerca GROQ_API_KEY nell'ambiente.
        """
        self.data_dir = Path(data_dir)
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        
        # Configurazione Groq
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        if not self.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY deve essere fornita come parametro o variabile d'ambiente"
            )
        
        # Configurazione LlamaIndex Settings
        print("  Configurazione LLM Groq...")
        Settings.llm = Groq(
            model="llama-3.3-70b-versatile",
            api_key=self.groq_api_key,
            temperature=0.1,
        )
        # Groq non fornisce embeddings, usiamo HuggingFace
        print("  Caricamento modello embeddings HuggingFace (può richiedere alcuni secondi al primo avvio)...")
        Settings.embed_model = HuggingFaceEmbedding(
            model_name="BAAI/bge-small-en-v1.5",
        )
        print("  ✓ Modello embeddings caricato")
        
        # Inizializza ChromaDB
        print("  Inizializzazione ChromaDB...")
        self.persist_dir.mkdir(exist_ok=True)
        chroma_client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        
        # Ottieni o crea la collection
        print("  Creazione/accesso collection ChromaDB...")
        try:
            chroma_collection = chroma_client.get_or_create_collection(
                name=self.collection_name
            )
        except Exception:
            chroma_collection = chroma_client.create_collection(
                name=self.collection_name
            )
        
        # Crea ChromaVectorStore
        print("  Configurazione VectorStore...")
        vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
        
        # Crea StorageContext
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        # Carica o crea l'indice
        print("  Caricamento/creazione indice...")
        self.index = self._load_or_create_index(storage_context, vector_store)
        
        # Crea QueryEngine per interrogare la knowledge base
        print("  Configurazione QueryEngine...")
        self.query_engine = self.index.as_query_engine(
            similarity_top_k=5,
            response_mode="tree_summarize",
        )
        print("  ✓ Knowledge Base Engine inizializzato")
    
    def _load_or_create_index(
        self, storage_context: StorageContext, vector_store: ChromaVectorStore
    ) -> VectorStoreIndex:
        """
        Carica un indice esistente o ne crea uno nuovo.
        
        Args:
            storage_context: StorageContext per la persistenza.
            vector_store: ChromaVectorStore configurato.
            
        Returns:
            VectorStoreIndex caricato o creato.
        """
        try:
            # Prova a caricare un indice esistente
            index = load_index_from_storage(storage_context)
            print(f"✓ Indice caricato da {self.persist_dir}")
            return index
        except Exception:
            # Se non esiste, crea un nuovo indice vuoto
            print(f"✓ Creazione nuovo indice in {self.persist_dir}")
            return VectorStoreIndex.from_documents(
                documents=[],
                storage_context=storage_context,
            )
    
    def load_documents_from_data_dir(self) -> int:
        """
        Carica tutti i PDF dalla cartella data/ e li aggiunge all'indice.
        
        Returns:
            Numero di documenti caricati.
        """
        if not self.data_dir.exists():
            print(f"⚠ Directory {self.data_dir} non trovata. Creazione...")
            self.data_dir.mkdir(exist_ok=True)
            return 0
        
        # Trova tutti i file PDF
        pdf_files = list(self.data_dir.glob("*.pdf"))
        
        if not pdf_files:
            print(f"⚠ Nessun file PDF trovato in {self.data_dir}")
            return 0
        
        print(f"📄 Trovati {len(pdf_files)} file PDF in {self.data_dir}")
        
        # Carica i documenti usando DocumentLoader
        loader = DocumentLoader()
        total_docs = 0
        
        for pdf_file in pdf_files:
            try:
                print(f"  Caricamento: {pdf_file.name}...")
                documents = loader.load_documents_sync(file_path=str(pdf_file))
                
                # Aggiungi i documenti all'indice
                for doc in documents:
                    # Aggiungi metadati per identificare il tipo di documento
                    doc.metadata = doc.metadata or {}
                    doc.metadata["source_file"] = pdf_file.name
                    doc.metadata["source_path"] = str(pdf_file)
                    
                    # Prova a determinare il tipo di documento dal nome del file
                    filename_lower = pdf_file.name.lower()
                    if any(keyword in filename_lower for keyword in ["contratto", "contract", "accordo", "agreement"]):
                        doc.metadata["doc_type"] = "contract"
                    elif any(keyword in filename_lower for keyword in ["racconto", "story", "narrativa", "narrative"]):
                        doc.metadata["doc_type"] = "narrative"
                    else:
                        doc.metadata["doc_type"] = "unknown"
                    
                    self.index.insert(doc)
                    total_docs += 1
                
                print(f"  ✓ {pdf_file.name} caricato ({len(documents)} documenti)")
            except Exception as e:
                print(f"  ✗ Errore nel caricamento di {pdf_file.name}: {e}")
        
        # Salva l'indice
        self.index.storage_context.persist(persist_dir=str(self.persist_dir))
        print(f"✓ Totale documenti indicizzati: {total_docs}")
        
        return total_docs
    
    def _extract_document_name_from_query(self, query: str) -> Optional[str]:
        """
        Estrae il nome del documento dalla query se presente.
        
        Cerca riferimenti a documenti specifici nella query usando pattern matching
        e confronta con i file PDF disponibili nella directory data/.
        Cerca anche per titoli di racconti/contratti usando matching semantico.
        
        Args:
            query: Query dell'utente.
            
        Returns:
            Nome del file PDF se trovato, altrimenti None.
        """
        import re
        
        query_lower = query.lower()
        
        # Ottieni la lista di tutti i file PDF disponibili
        pdf_files = list(self.data_dir.glob("*.pdf"))
        pdf_names = [f.name for f in pdf_files]
        
        # Pattern per trovare riferimenti a documenti nella query
        # Esempi: "racconto X", "documento Y", "nel file Z", "contratto X"
        patterns = [
            r'(?:nel|del|dal|sul|al)\s+(?:racconto|documento|file|contratto|storia)\s+["\']?([^"\']+)["\']?',
            r'(?:racconto|documento|file|contratto|storia)\s+["\']?([^"\']+)["\']?',
            r'["\']([^"\']+\.pdf)["\']',
            r'([a-z0-9_\-]+\.pdf)',  # Nome file diretto
        ]
        
        # Cerca pattern nella query
        for pattern in patterns:
            matches = re.finditer(pattern, query_lower)
            for match in matches:
                candidate = match.group(1).strip()
                
                # Rimuovi estensione se presente
                candidate_no_ext = candidate.replace('.pdf', '').strip()
                
                # Cerca corrispondenze esatte o parziali nei nomi dei file
                for pdf_name in pdf_names:
                    pdf_name_lower = pdf_name.lower()
                    pdf_name_no_ext = pdf_name_lower.replace('.pdf', '')
                    
                    # Corrispondenza esatta
                    if candidate == pdf_name_lower or candidate_no_ext == pdf_name_no_ext:
                        return pdf_name
                    
                    # Corrispondenza parziale (il candidato è contenuto nel nome del file o viceversa)
                    if candidate in pdf_name_no_ext or pdf_name_no_ext in candidate:
                        return pdf_name
        
        # Estrai il titolo del racconto/contratto dalla query
        # Pattern per estrarre titoli tra virgolette o dopo "racconto", "contratto", ecc.
        title_patterns = [
            r'(?:racconto|contratto|documento|storia|file)\s+["\']([^"\']+)["\']',
            r'["\']([^"\']+)["\']',
            r'(?:del|della|dello)\s+(?:racconto|contratto|documento|storia)\s+([A-Z][^?.,!]+?)(?:\?|\.|,|!|$)',
            r'(?:racconto|contratto|documento|storia)\s+([A-Z][^?.,!]+?)(?:\?|\.|,|!|$)',
        ]
        
        extracted_title = None
        for pattern in title_patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                extracted_title = match.group(1).strip()
                # Rimuovi eventuali virgolette rimaste
                extracted_title = extracted_title.strip('"\'')
                # Rimuovi il punto interrogativo finale se presente
                extracted_title = extracted_title.rstrip('?.,!')
                if len(extracted_title) > 3:  # Almeno 3 caratteri per essere valido
                    break
        
        # Cerca anche per parole chiave nel nome del file
        # Se la query contiene parole che corrispondono a parti del nome del file
        query_words = set(re.findall(r'\b\w+\b', query_lower))
        best_match = None
        best_score = 0
        
        for pdf_name in pdf_names:
            pdf_name_lower = pdf_name.lower()
            # Sostituisci underscore e trattini con spazi per estrarre correttamente le parole
            pdf_name_normalized = pdf_name_lower.replace('_', ' ').replace('-', ' ').replace('.pdf', '')
            pdf_words = set(re.findall(r'\b\w+\b', pdf_name_normalized))
            
            # Calcola lo score basato su parole in comune
            common_words = query_words.intersection(pdf_words)
            # Rimuovi parole comuni non significative
            # NOTA: Non includiamo parole che potrebbero essere parte del titolo (es. "tazze", "rotte", "nodo", "nebbia")
            stop_words = {'il', 'la', 'lo', 'gli', 'le', 'di', 'del', 'della', 'dei', 'delle', 
                         'nel', 'nella', 'nei', 'nelle', 'un', 'una', 'uno', 'e', 'o', 'a', 'ad',
                         'che', 'per', 'con', 'su', 'sul', 'sulla', 'sui', 'sulle', 'al', 'alla',
                         'alle', 'degli', 'dello', 'della', 'de', 'da', 'dal', 'dalla', 'dai',
                         'dalle', 'in', 'tra', 'fra', 'pdf', 'file', 'documento', 'racconto',
                         'contratto', 'storia', 'qual', 'cosa', 'chi', 'come', 'quando', 'dove',
                         'perché', 'quale', 'quali', 'questo', 'questa', 'questi', 'queste',
                         'colpo', 'scena', 'delle', 'degli'}
            common_words = common_words - stop_words
            
            # Se abbiamo un titolo estratto, confrontalo con il nome del file
            if extracted_title:
                title_words = set(re.findall(r'\b\w+\b', extracted_title.lower()))
                title_common = title_words.intersection(pdf_words) - stop_words
                # Anche se c'è solo una parola in comune, potrebbe essere sufficiente se è significativa
                if len(title_common) >= 1:
                    score = len(title_common) * 3  # Peso maggiore per match con titolo
                    if score > best_score:
                        best_score = score
                        best_match = pdf_name
                    continue
            
            # Altrimenti usa il matching normale
            # Abbassa la soglia a 1 parola in comune se non abbiamo un titolo estratto
            min_words = 1 if not extracted_title else 2
            if len(common_words) >= min_words:
                score = len(common_words)
                if score > best_score:
                    best_score = score
                    best_match = pdf_name
        
        if best_match:
            return best_match
        
        return None
    
    def query(self, query: str, doc_type: Optional[str] = None) -> str:
        """
        Interroga la knowledge base con filtri di metadati per documenti specifici.
        
        Args:
            query: Query dell'utente.
            doc_type: Tipo di documento da cercare ("contract", "narrative", None per tutti).
            
        Returns:
            Risposta dalla knowledge base.
        """
        # Estrae il nome del documento dalla query se presente
        document_name = self._extract_document_name_from_query(query)
        
        # Costruisce i filtri di metadati
        filters = []
        
        # Filtro per tipo di documento
        if doc_type:
            filters.append(
                MetadataFilter(
                    key="doc_type",
                    value=doc_type,
                    operator=FilterOperator.EQ,
                )
            )
        
        # Filtro per nome del file specifico
        if document_name:
            filters.append(
                MetadataFilter(
                    key="source_file",
                    value=document_name,
                    operator=FilterOperator.EQ,
                )
            )
        
        # Crea un nuovo query engine con i filtri se necessario
        if filters:
            metadata_filters = MetadataFilters(filters=filters)
            query_engine = self.index.as_query_engine(
                similarity_top_k=5,
                response_mode="tree_summarize",
                filters=metadata_filters,
            )
        else:
            query_engine = self.query_engine
        
        # Esegue la query
        response = query_engine.query(query)
        return str(response)
    
    def get_document_count(self) -> int:
        """
        Restituisce il numero di documenti nell'indice.
        
        Returns:
            Numero di documenti indicizzati.
        """
        # Nota: Questo è un'approssimazione
        # In produzione, potresti voler tracciare il conteggio esatto
        try:
            return len(self.index.docstore.docs)
        except:
            return 0
