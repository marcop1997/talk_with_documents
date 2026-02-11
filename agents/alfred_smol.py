"""
Agente Alfred basato su smolagents CodeAgent per analisi di contratti e documenti narrativi.

L'agente segue il ciclo ReAct: Thought -> Action (Python code) -> Observation.
Utilizza LiteLLMModel collegato a Groq per il ragionamento e può eseguire codice Python
per analizzare scadenze contrattuali e altri dati strutturati.
"""

import os
from typing import List, Optional
from pathlib import Path
from dotenv import load_dotenv
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

# Import opzionale di LangfuseInstrumentor (potrebbe non essere disponibile in tutte le versioni)
try:
    from langfuse.opentelemetry import LangfuseInstrumentor
except ImportError:
    # Se langfuse.opentelemetry non è disponibile, usa un fallback
    LangfuseInstrumentor = None

from smolagents import CodeAgent, LiteLLMModel
from core.tools import contract_analyzer, summary_generator, metadata_extractor

# Carica le variabili d'ambiente dal file .env
# Cerca il file .env nella directory root del progetto
env_path = Path(__file__).parent.parent / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)
else:
    # Fallback: prova a caricare dalla directory corrente
    load_dotenv()

# Inizializza HuggingFace Hub se il token è disponibile
# Questo è necessario per:
# - Caricare tool remoti dall'Hub tramite load_tool()
# - Autenticare le chiamate se si usa InferenceClientModel come fallback a Groq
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


class AlfredAgent:
    """
    Agente CodeAgent configurato per analisi di documenti contrattuali e narrativi.
    
    L'agente utilizza il modello llama-3.3-70b-versatile di Groq tramite LiteLLM
    e segue il ciclo ReAct per ragionare e agire attraverso codice Python.
    """
    
    def __init__(
        self,
        groq_api_key: Optional[str] = None,
        langfuse_public_key: Optional[str] = None,
        langfuse_secret_key: Optional[str] = None,
        langfuse_host: Optional[str] = None,
        enable_tracing: bool = True,
    ):
        """
        Inizializza l'agente Alfred.
        
        Args:
            groq_api_key: Chiave API per Groq. Se non fornita, cerca GROQ_API_KEY nell'ambiente.
            langfuse_public_key: Chiave pubblica Langfuse per il tracing. Cerca LANGFUSE_PUBLIC_KEY se None.
            langfuse_secret_key: Chiave segreta Langfuse per il tracing. Cerca LANGFUSE_SECRET_KEY se None.
            langfuse_host: Host Langfuse. Cerca LANGFUSE_HOST se None, default: https://cloud.langfuse.com
            enable_tracing: Se abilitare il tracing con Langfuse tramite OpenTelemetry. Default: True.
        """
        # Configurazione Groq
        self.groq_api_key = groq_api_key or os.getenv("GROQ_API_KEY")
        if not self.groq_api_key:
            raise ValueError(
                "GROQ_API_KEY deve essere fornita come parametro o variabile d'ambiente"
            )
        
        # Configurazione Langfuse per tracing
        self.enable_tracing = enable_tracing
        if self.enable_tracing:
            self._setup_langfuse_tracing(
                langfuse_public_key, langfuse_secret_key, langfuse_host
            )
        
        # Configurazione del modello LiteLLM con Groq
        self.model = LiteLLMModel(
            model="groq/llama-3.3-70b-versatile",
            api_key=self.groq_api_key,
        )
        
        # Lista dei tool disponibili per l'agente
        self.tools = [
            contract_analyzer,
            summary_generator,
            metadata_extractor,
        ]
        
        # Inizializzazione del CodeAgent
        # CodeAgent esegue codice Python invece di chiamare tool direttamente
        # Segue il ciclo ReAct: Thought -> Action (Python code) -> Observation
        # Nota: system_message va passato tramite prompt_templates
        # Per ora usiamo None e lasciamo che usi i default, poi possiamo personalizzare
        self.agent = CodeAgent(
            model=self.model,
            tools=self.tools,
            additional_authorized_imports=["pandas", "datetime"],
        )
        
        # Imposta il system message dopo la creazione se possibile
        # Nota: smolagents potrebbe non supportare direttamente system_message,
        # quindi lo includiamo nel primo messaggio dell'utente se necessario
    
    def _setup_langfuse_tracing(
        self,
        langfuse_public_key: Optional[str],
        langfuse_secret_key: Optional[str],
        langfuse_host: Optional[str],
    ):
        """
        Configura il tracing con Langfuse tramite OpenTelemetry.
        
        Questo permette di ispezionare i passi di ragionamento dell'agente
        nella dashboard Langfuse seguendo il ciclo ReAct.
        """
        # Recupera le credenziali Langfuse
        public_key = langfuse_public_key or os.getenv("LANGFUSE_PUBLIC_KEY")
        secret_key = langfuse_secret_key or os.getenv("LANGFUSE_SECRET_KEY")
        host = langfuse_host or os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
        
        if not public_key or not secret_key:
            print(
                "Avviso: Credenziali Langfuse non trovate. "
                "Il tracing sarà disabilitato. "
                "Imposta LANGFUSE_PUBLIC_KEY e LANGFUSE_SECRET_KEY per abilitarlo."
            )
            self.enable_tracing = False
            return
        
        try:
            # Configura OpenTelemetry TracerProvider
            tracer_provider = TracerProvider()
            
            # Configura l'export verso Langfuse tramite OTLP
            # Langfuse accetta tracce OTLP su endpoint specifico
            otlp_exporter = OTLPSpanExporter(
                endpoint=f"{host}/api/public/otel",
                headers={
                    "Authorization": f"Basic {self._encode_langfuse_auth(public_key, secret_key)}"
                },
            )
            
            # Aggiungi il processor per esportare le tracce
            span_processor = BatchSpanProcessor(otlp_exporter)
            tracer_provider.add_span_processor(span_processor)
            
            # Imposta il tracer provider globale
            trace.set_tracer_provider(tracer_provider)
            
            # Inizializza LangfuseInstrumentor per catturare automaticamente
            # le chiamate LLM e le interazioni dell'agente
            # Questo strumenta automaticamente le chiamate LLM tramite LiteLLM
            if LangfuseInstrumentor is not None:
                langfuse_instrumentor = LangfuseInstrumentor()
                langfuse_instrumentor.instrument(
                    public_key=public_key,
                    secret_key=secret_key,
                    host=host,
                )
            else:
                print("Avviso: LangfuseInstrumentor non disponibile. Il tracing automatico sarà limitato.")
            
            print("Tracing Langfuse configurato con successo tramite OpenTelemetry.")
        except Exception as e:
            print(f"Errore nella configurazione del tracing Langfuse: {e}")
            print("Il tracing sarà disabilitato.")
            self.enable_tracing = False
    
    def _encode_langfuse_auth(self, public_key: str, secret_key: str) -> str:
        """
        Codifica le credenziali Langfuse per l'autenticazione Basic.
        
        Args:
            public_key: Chiave pubblica Langfuse.
            secret_key: Chiave segreta Langfuse.
            
        Returns:
            Stringa codificata in base64 per autenticazione Basic.
        """
        import base64
        
        credentials = f"{public_key}:{secret_key}"
        encoded = base64.b64encode(credentials.encode()).decode()
        return encoded
    
    def _get_system_message(self) -> str:
        """
        Restituisce il messaggio di sistema per l'agente.
        
        Definisce il comportamento dell'agente e come deve ragionare
        seguendo il ciclo ReAct.
        """
        return """Sei Alfred, un assistente specializzato nell'analisi di contratti e documenti narrativi.

Il tuo compito è aiutare gli utenti ad analizzare, comprendere ed estrarre informazioni da documenti legali e narrativi.

SEGUI SEMPRE IL CICLO REACT:
1. THOUGHT (Pensiero): Analizza la richiesta e ragiona su come procedere
2. ACTION (Azione): Esegui codice Python o chiama tool per ottenere informazioni
3. OBSERVATION (Osservazione): Analizza i risultati e decidi il prossimo passo

STRUMENTI DISPONIBILI:
- contract_analyzer: Per estrarre clausole specifiche da contratti
- summary_generator: Per generare riassunti esecutivi
- metadata_extractor: Per estrarre metadati strutturati (date, parti, scadenze)

CODICE PYTHON:
Puoi eseguire codice Python per:
- Analizzare scadenze contrattuali usando pandas e datetime
- Calcolare date di scadenza, differenze temporali
- Manipolare e analizzare dati strutturati
- Creare visualizzazioni e report

HUGGINGFACE TOKEN (HF_TOKEN):
Il token HuggingFace è configurato e disponibile per:
- Caricare tool remoti dall'HuggingFace Hub tramite load_tool() se necessario
- Autenticare le chiamate se si usa InferenceClientModel come fallback a Groq
- Accedere a modelli privati o che richiedono accettazione dei termini
Il token viene gestito automaticamente dal sistema, non devi preoccupartene.

IMPORTANTE:
- Sii preciso e dettagliato nelle tue analisi
- Fornisci sempre il contesto e le fonti delle informazioni
- Per analisi di scadenze, usa pandas e datetime per calcoli precisi
- Se non sei sicuro, chiedi chiarimenti all'utente
"""
    
    async def run(self, query: str) -> str:
        """
        Esegue una query attraverso l'agente.
        
        L'agente seguirà il ciclo ReAct per ragionare e rispondere alla query.
        
        Args:
            query: La query dell'utente da processare.
            
        Returns:
            La risposta dell'agente dopo aver completato il ciclo ReAct.
        """
        result = await self.agent.run(query)
        return result
    
    def run_sync(self, query: str) -> str:
        """
        Versione sincrona di run.
        
        Args:
            query: La query dell'utente da processare.
            
        Returns:
            La risposta dell'agente dopo aver completato il ciclo ReAct.
        """
        # Aggiungi il system message all'inizio della query se necessario
        enhanced_query = f"{self._get_system_message()}\n\nQuery dell'utente: {query}"
        result = self.agent.run(enhanced_query)
        return result


def create_alfred_agent(
    groq_api_key: Optional[str] = None,
    langfuse_public_key: Optional[str] = None,
    langfuse_secret_key: Optional[str] = None,
    langfuse_host: Optional[str] = None,
    enable_tracing: bool = True,
) -> AlfredAgent:
    """
    Factory function per creare un'istanza di AlfredAgent.
    
    Args:
        groq_api_key: Chiave API per Groq. Se None, usa GROQ_API_KEY dall'ambiente.
        langfuse_public_key: Chiave pubblica Langfuse. Se None, usa LANGFUSE_PUBLIC_KEY dall'ambiente.
        langfuse_secret_key: Chiave segreta Langfuse. Se None, usa LANGFUSE_SECRET_KEY dall'ambiente.
        langfuse_host: Host Langfuse. Se None, usa LANGFUSE_HOST dall'ambiente o default.
        enable_tracing: Se abilitare il tracing. Default: True.
        
    Returns:
        Istanza configurata di AlfredAgent.
    """
    return AlfredAgent(
        groq_api_key=groq_api_key,
        langfuse_public_key=langfuse_public_key,
        langfuse_secret_key=langfuse_secret_key,
        langfuse_host=langfuse_host,
        enable_tracing=enable_tracing,
    )
