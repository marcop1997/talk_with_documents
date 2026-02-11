"""
Router intelligente per decidere quale framework agente utilizzare.

Funziona come un 'Vigile Urbano' del progetto, analizzando la domanda dell'utente
e instradandola al framework più appropriato:
- SMOLAGENTS: Calcoli numerici, manipolazione dati, script Python
- LLAMAINDEX: Ricerca diretta RAG in documenti lunghi
- LANGGRAPH: Compiti critici multi-fase con validazione
"""

import os
from typing import Literal, Optional, Tuple
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

# Carica variabili d'ambiente
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)
else:
    load_dotenv()


class QuestionRouter:
    """
    Router intelligente che analizza le domande e decide quale framework utilizzare.
    
    Usa Groq per analizzare la query e determinare il framework più appropriato
    basandosi sulle caratteristiche della richiesta.
    """
    
    def __init__(self, groq_api_key: Optional[str] = None):
        """
        Inizializza il router.
        
        Args:
            groq_api_key: Chiave API Groq. Se None, cerca GROQ_API_KEY nell'ambiente.
        """
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        if not self.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY deve essere fornita come parametro o variabile d'ambiente"
            )
        
        # Inizializza ChatGroq per l'analisi delle query
        self.llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            groq_api_key=self.groq_api_key,
            temperature=0.1,  # Bassa temperatura per decisioni più deterministiche
        )
    
    def route_question(
        self, query: str, return_reasoning: bool = False
    ):
        """
        Analizza la query e determina quale framework utilizzare.
        
        Args:
            query: Domanda dell'utente da analizzare.
            return_reasoning: Se True, restituisce anche il ragionamento. Default: False.
            
        Returns:
            Se return_reasoning=False: nome del framework.
            Se return_reasoning=True: tupla (framework, ragionamento).
        """
        # Costruisce il prompt per l'analisi della query con ragionamento
        routing_prompt = f"""Sei un router intelligente che deve decidere quale framework AI utilizzare per rispondere a una domanda.

DOMANDA DELL'UTENTE: {query}

FRAMEWORK DISPONIBILI:

1. SMOLAGENTS:
   - Usa quando la domanda richiede:
     * Calcoli numerici o matematici
     * Manipolazione di dati strutturati (tabelle, liste, array)
     * Creazione di tabelle, grafici, report numerici
     * Esecuzione di piccoli script Python
     * Analisi di scadenze con calcoli di date
     * Operazioni su DataFrame pandas
   - Esempi: "Crea una tabella delle scadenze", "Calcola la differenza tra due date",
     "Genera un report con i totali", "Ordina i contratti per data"

2. LLAMAINDEX:
   - Usa quando la domanda richiede:
     * Ricerca diretta di informazioni specifiche nei documenti
     * Lettura di sezioni, capitoli, paragrafi specifici
     * Estrazione di informazioni da documenti molto lunghi
     * Query RAG semplici e dirette
     * "Cosa dice...", "Trova...", "Quale informazione..."
   - Esempi: "Cosa dice il capitolo 4?", "Trova la clausola di recesso",
     "Quali sono i termini di pagamento?", "Cosa succede in caso di violazione?"

3. LANGGRAPH:
   - Usa quando la domanda richiede:
     * Processi a più fasi con validazione
     * Compiti critici che necessitano verifica
     * Analisi complesse con controlli di qualità
     * Workflow sequenziali con step multipli
     * Validazione di conformità o correttezza
     * Generazione di report con controlli incrociati
   - Esempi: "Analizza questo contratto e verifica che non ci siano clausole contrarie alla legge X",
     "Controlla tutte le scadenze e genera un alert se qualcosa scade entro 30 giorni",
     "Valida il documento e se è completo genera il riassunto, altrimenti indica cosa manca"

ISTRUZIONI:
- Analizza attentamente la domanda dell'utente
- Identifica le caratteristiche principali della richiesta
- Scegli il framework più appropriato
- Spiega brevemente PERCHÉ hai scelto quel framework (1-2 frasi)
- Rispondi in formato JSON: {{"framework": "nome_framework", "reasoning": "spiegazione"}}

RISPOSTA (formato JSON):"""

        # Chiama il LLM per l'analisi con ragionamento
        messages = [
            SystemMessage(
                content="Sei un router esperto. Rispondi sempre in formato JSON valido con 'framework' e 'reasoning'."
            ),
            HumanMessage(content=routing_prompt),
        ]
        
        response = self.llm.invoke(messages)
        response_text = response.content.strip() if hasattr(response, "content") else str(response).strip()
        
        # Parse della risposta JSON
        import json
        try:
            # Estrae JSON dal testo se presente
            if "{" in response_text:
                json_start = response_text.find("{")
                json_end = response_text.rfind("}") + 1
                json_str = response_text[json_start:json_end]
                parsed = json.loads(json_str)
                framework = parsed.get("framework", "").strip().lower()
                reasoning = parsed.get("reasoning", "Nessun ragionamento fornito.")
            else:
                # Fallback: cerca il framework nel testo
                framework = response_text.lower()
                reasoning = "Analisi automatica della query."
        except:
            # Fallback se il parsing fallisce
            framework = response_text.lower()
            reasoning = "Analisi automatica della query."
        
        # Normalizza il framework
        if "smolagent" in framework:
            framework = "smolagents"
        elif "llamaindex" in framework or "llama-index" in framework:
            framework = "llamaindex"
        elif "langgraph" in framework or "lang-graph" in framework:
            framework = "langgraph"
        else:
            # Default: usa llamaindex per ricerche generiche
            framework = "llamaindex"
            reasoning = "Query generica, uso LlamaIndex per ricerca RAG standard."
        
        if return_reasoning:
            return framework, reasoning
        return framework
    
    def route_and_execute(
        self,
        query: str,
        kb_engine=None,
        verbose: bool = True,
    ) -> Tuple[str, str]:
        """
        Analizza la query, instrada al framework appropriato ed esegue.
        
        Args:
            query: Domanda dell'utente.
            kb_engine: Istanza di KnowledgeBaseEngine (necessaria per llamaindex e langgraph).
            verbose: Se mostrare informazioni di routing. Default: True.
            
        Returns:
            Tupla (risposta, framework_selezionato) generata dall'agente appropriato.
        """
        # Determina il framework da utilizzare con ragionamento
        framework, reasoning = self.route_question(query, return_reasoning=True)
        
        if verbose:
            framework_names = {
                "smolagents": "🤖 SMOLAGENTS",
                "llamaindex": "📚 LLAMAINDEX",
                "langgraph": "🔄 LANGGRAPH",
            }
            print(f"\n🎯 Router: Framework selezionato → {framework_names.get(framework, framework.upper())}")
            print(f"💭 Ragionamento: {reasoning}\n")
        
        # Instrada al framework appropriato
        if framework == "smolagents":
            response = self._execute_smolagents(query)
        elif framework == "llamaindex":
            response = self._execute_llamaindex(query, kb_engine)
        elif framework == "langgraph":
            response = self._execute_langgraph(query, kb_engine)
        else:
            raise ValueError(f"Framework non riconosciuto: {framework}")
        
        return response, framework
    
    def _execute_smolagents(self, query: str) -> str:
        """
        Esegue la query usando smolagents.
        
        Args:
            query: Domanda dell'utente.
            
        Returns:
            Risposta generata da smolagents.
        """
        from agents.alfred_smol import AlfredAgent
        
        agent = AlfredAgent(enable_tracing=False)
        return agent.run_sync(query)
    
    def _execute_llamaindex(self, query: str, kb_engine) -> str:
        """
        Esegue la query usando LlamaIndex.
        
        Args:
            query: Domanda dell'utente.
            kb_engine: Istanza di KnowledgeBaseEngine.
            
        Returns:
            Risposta generata da LlamaIndex.
        """
        if kb_engine is None:
            raise ValueError(
                "KnowledgeBaseEngine è richiesta per LlamaIndex. "
                "Passa kb_engine al metodo route_and_execute."
            )
        
        # Usa direttamente il query engine della knowledge base
        # LlamaIndex è ottimizzato per ricerche dirette RAG
        return kb_engine.query(query)
    
    def _execute_langgraph(self, query: str, kb_engine) -> str:
        """
        Esegue la query usando LangGraph.
        
        Args:
            query: Domanda dell'utente.
            kb_engine: Istanza di KnowledgeBaseEngine.
            
        Returns:
            Risposta generata da LangGraph.
        """
        if kb_engine is None:
            raise ValueError(
                "KnowledgeBaseEngine è richiesta per LangGraph. "
                "Passa kb_engine al metodo route_and_execute."
            )
        
        from agents.alfred_langgraph import AlfredLangGraphAgent
        
        # Crea l'agente LangGraph usando la stessa knowledge base
        agent = AlfredLangGraphAgent(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            persist_dir="./chroma_db",
            collection_name="knowledge_base",
        )
        
        # Sostituisci il query engine con quello della knowledge base esistente
        agent.search_node.query_engine = kb_engine.query_engine
        
        # Esegue la query attraverso il workflow ciclico
        state = agent.query(query)
        return agent.get_final_response(state)


def route_question(query: str) -> Literal["smolagents", "llamaindex", "langgraph"]:
    """
    Funzione di convenienza per instradare una query.
    
    Args:
        query: Domanda dell'utente da analizzare.
        
    Returns:
        Nome del framework da utilizzare.
    """
    router = QuestionRouter()
    return router.route_question(query)


def route_and_execute(
    query: str,
    kb_engine=None,
    verbose: bool = True,
) -> Tuple[str, str]:
    """
    Funzione di convenienza per instradare ed eseguire una query.
    
    Args:
        query: Domanda dell'utente.
        kb_engine: Istanza di KnowledgeBaseEngine (necessaria per llamaindex e langgraph).
        verbose: Se mostrare informazioni di routing. Default: True.
        
    Returns:
        Tupla (risposta, framework_selezionato) generata dall'agente appropriato.
    """
    router = QuestionRouter()
    return router.route_and_execute(query, kb_engine=kb_engine, verbose=verbose)
