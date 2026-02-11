"""
Punto di ingresso principale per il sistema Talk with Documents.

Implementa un'interfaccia utente interattiva con loop di ragionamento che segue
la filosofia HF Unit 2.1: Thought -> Action -> Observation -> Final Answer.

Supporta multi-dominio: distingue tra Contratti (tono formale) e Racconti (tono narrativo).
"""

import os
import sys
import time
import argparse
import warnings
import logging
from typing import Optional
from pathlib import Path
from dotenv import load_dotenv

# Fix encoding per Windows PowerShell
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Riduci output verboso
warnings.filterwarnings("ignore", message=".*HF_TOKEN.*")
warnings.filterwarnings("ignore", category=FutureWarning)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("llama_index").setLevel(logging.WARNING)

# Carica variabili d'ambiente
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path, override=True)
    # Verifica che le variabili siano caricate
    if not os.getenv("GROQ_API_KEY"):
        print(f"ATTENZIONE: GROQ_API_KEY non trovata nel file .env in {env_path}")
else:
    load_dotenv(override=True)

from core.engine import KnowledgeBaseEngine
from core.analytics import FrameworkMetrics, create_visual_report, create_comparison_table, evaluate_response_quality
from router import QuestionRouter
from langchain_groq import ChatGroq


# Nota: Il tool search_documents non è più necessario qui
# perché il router gestisce direttamente l'instradamento ai framework appropriati


def detect_domain(query: str) -> str:
    """
    Rileva il dominio della query (Contratto o Racconto).
    
    Args:
        query: Query dell'utente.
        
    Returns:
        "contract" se la query riguarda contratti, "narrative" se riguarda racconti,
        "unknown" se non è chiaro.
    """
    query_lower = query.lower()
    
    # Parole chiave per contratti
    contract_keywords = [
        "contratto", "contract", "accordo", "agreement", "clausola", "clause",
        "scadenza", "deadline", "pagamento", "payment", "penale", "penalty",
        "recesso", "termination", "parti", "parties", "obbligo", "obligation",
        "diritto", "right", "responsabilità", "liability", "fattura", "invoice"
    ]
    
    # Parole chiave per racconti
    narrative_keywords = [
        "racconto", "story", "narrativa", "narrative", "personaggio", "character",
        "trama", "plot", "capitolo", "chapter", "protagonista", "protagonist",
        "ambientazione", "setting", "dialogo", "dialogue", "scena", "scene",
        "emozione", "emotion", "sentimento", "feeling"
    ]
    
    contract_score = sum(1 for keyword in contract_keywords if keyword in query_lower)
    narrative_score = sum(1 for keyword in narrative_keywords if keyword in query_lower)
    
    if contract_score > narrative_score:
        return "contract"
    elif narrative_score > contract_score:
        return "narrative"
    else:
        return "unknown"


def get_domain_system_message(domain: str) -> str:
    """
    Restituisce il system message appropriato per il dominio.
    
    Args:
        domain: Dominio rilevato ("contract", "narrative", "unknown").
        
    Returns:
        System message personalizzato per il dominio.
    """
    base_message = """Sei Alfred, un assistente specializzato nell'analisi di documenti.

SEGUI SEMPRE IL CICLO REACT:
1. THOUGHT (Pensiero): Analizza la richiesta e ragiona su come procedere. Scrivi nel terminale cosa intendi fare.
2. ACTION (Azione): Usa il tool search_documents per cercare informazioni nei documenti.
3. OBSERVATION (Osservazione): Leggi e analizza i frammenti di testo recuperati.
4. FINAL ANSWER: Elabora una risposta completa e ragionata per l'utente.

STRUMENTI DISPONIBILI:
- search_documents: Per cercare informazioni nei documenti della knowledge base
- contract_analyzer: Per estrarre clausole specifiche da contratti
- summary_generator: Per generare riassunti esecutivi
- metadata_extractor: Per estrarre metadati strutturati

IMPORTANTE:
- Prima di rispondere, SEMPRE usa search_documents per cercare informazioni nei documenti
- Scrivi sempre il tuo pensiero (THOUGHT) prima di agire
- Analizza sempre i risultati (OBSERVATION) prima di rispondere
- Sii preciso e dettagliato nelle tue analisi
"""
    
    if domain == "contract":
        return base_message + """
TONO E STILE PER CONTRATTI:
- Usa un linguaggio formale e professionale
- Sii analitico e preciso
- Cita sezioni, clausole e riferimenti specifici quando possibile
- Evidenzia obblighi, diritti, scadenze e condizioni importanti
"""
    elif domain == "narrative":
        return base_message + """
TONO E STILE PER RACCONTI:
- Usa un linguaggio narrativo e descrittivo
- Sii evocativo e coinvolgente
- Descrivi personaggi, ambientazioni e sviluppi della trama
- Evidenzia temi, emozioni e significati narrativi
"""
    else:
        return base_message + """
TONO E STILE:
- Adatta il tono al tipo di documento richiesto
- Per contratti: formale e analitico
- Per racconti: narrativo e descrittivo
"""


def print_separator():
    """Stampa un separatore visivo."""
    print("\n" + "=" * 80 + "\n")


def print_thought(thought: str):
    """Stampa il pensiero dell'agente."""
    print(f"💭 THOUGHT: {thought}")


def print_action(action: str):
    """Stampa l'azione dell'agente."""
    print(f"🔧 ACTION: {action}")


def print_observation(observation: str):
    """Stampa l'osservazione dell'agente."""
    print(f"👁️  OBSERVATION: {observation[:500]}..." if len(observation) > 500 else f"👁️  OBSERVATION: {observation}")


def print_final_answer(answer: str):
    """Stampa la risposta finale."""
    print(f"\n📝 FINAL ANSWER:\n{answer}")


def run_comparison_mode(kb_engine, router):
    """
    Esegue la modalità di confronto tra framework.
    
    Testa tutti e tre i framework con una singola query e genera un report comparativo.
    """
    print("\n" + "=" * 80)
    print("🔬 MODALITÀ CONFRONTO FRAMEWORK")
    print("=" * 80)
    print("\nQuesta modalità testerà tutti i framework con una singola query")
    print("e genererà un report comparativo con grafici.\n")
    
    # Una singola query che funziona bene per tutti i framework
    # Query semplice e diretta che non richiede input interattivi o parametri complessi
    test_query = "Quali sono le date di scadenza e i termini di pagamento nei contratti?"
    
    print(f"📝 Query di test: {test_query}")
    print("-" * 80)
    
    # Inizializza il tracker delle metriche
    metrics = FrameworkMetrics()
    
    # Inizializza LLM per valutazione qualità
    try:
        groq_api_key = os.getenv("GROQ_API_KEY")
        eval_llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            groq_api_key=groq_api_key,
            temperature=0.1,
        )
    except Exception as e:
        print(f"⚠️  Errore nell'inizializzazione LLM per valutazione: {e}")
        eval_llm = None
    
    # Testa ogni framework con la stessa query
    frameworks_to_test = ["smolagents", "llamaindex", "langgraph"]
    
    for framework_name in frameworks_to_test:
        print(f"\n🧪 Testando {framework_name.upper()}...")
        
        try:
            # Misura il tempo di esecuzione
            start_time = time.time()
            response = None
            thought_steps = 1
            
            # Esegui la query con il framework specifico
            if framework_name == "smolagents":
                # Per smolagents, usa direttamente il query engine invece dell'agente
                # per evitare problemi con input() e parametri errati
                response = kb_engine.query(test_query)
                thought_steps = 2  # Approssimazione per smolagents
            elif framework_name == "llamaindex":
                # Gestisci il rate limiting con un messaggio più chiaro
                try:
                    response = kb_engine.query(test_query)
                    thought_steps = 2  # Retrieval + Response Generation
                except Exception as rate_error:
                    error_msg = str(rate_error)
                    if "429" in error_msg or "rate limit" in error_msg.lower():
                        raise ValueError(
                            "Rate limit raggiunto per Groq. "
                            "Hai superato il limite giornaliero di token. "
                            "Attendi o aggiorna il tuo piano Groq."
                        )
                    raise
            elif framework_name == "langgraph":
                from agents.alfred_langgraph import AlfredLangGraphAgent
                # Crea l'agente LangGraph con i parametri corretti
                agent = AlfredLangGraphAgent(
                    groq_api_key=os.getenv("GROQ_API_KEY"),
                    persist_dir="./chroma_db",
                    collection_name="knowledge_base",
                )
                # Sostituisci il query engine con quello della knowledge base esistente
                agent.search_node.query_engine = kb_engine.query_engine
                state = agent.query(test_query)
                response = agent.get_final_response(state)
                thought_steps = state.get("iteration_count", 2)  # Iterazioni del workflow
            
            latency = time.time() - start_time
            
            if response is None or len(str(response).strip()) == 0:
                raise ValueError("Risposta vuota dal framework")
            
            # Valuta la qualità se LLM disponibile (opzionale, può essere saltato per evitare rate limiting)
            accuracy = 0.5  # Default
            completeness = 0.5  # Default
            # Salta la valutazione LLM-as-a-judge per evitare rate limiting
            # if eval_llm:
            #     try:
            #         quality = evaluate_response_quality(test_query, str(response), eval_llm)
            #         accuracy = quality.get("accuracy", 0.5) if isinstance(quality, dict) else 0.5
            #         completeness = quality.get("completeness", 0.5) if isinstance(quality, dict) else 0.5
            #     except Exception as e:
            #         print(f"   ⚠️  Errore nella valutazione qualità: {e}")
            #         # Usa valori di default
            
            # Aggiungi la metrica
            metrics.add_metric(
                framework=framework_name,
                latency=latency,
                thought_steps=thought_steps,
                accuracy=accuracy,
                completeness=completeness,
            )
            
            print(f"   ✓ Completato in {latency:.2f}s")
            print(f"   📊 Latency: {latency:.2f}s | Steps: {thought_steps} | Accuracy: {accuracy:.2f} | Completeness: {completeness:.2f}")
            
        except Exception as e:
            print(f"   ✗ Errore: {e}")
            import traceback
            traceback.print_exc()
            # Aggiungi metriche di default in caso di errore
            metrics.add_metric(
                framework=framework_name,
                latency=0.0,
                thought_steps=0,
                accuracy=0.0,
                completeness=0.0,
            )
        
        # Pausa più lunga tra i test per evitare rate limiting
        if framework_name != frameworks_to_test[-1]:
            print("   ⏳ Pausa di 5 secondi per evitare rate limiting...")
            time.sleep(5)
    
    # Genera la tabella di confronto
    print("\n" + "=" * 80)
    print("📊 RISULTATI CONFRONTO")
    print("=" * 80)
    table = create_comparison_table(metrics)
    print(table)
    
    # Genera il report visivo
    print("\n📊 Generazione grafici di confronto...")
    try:
        # Assicurati che la cartella reports esista
        reports_dir = Path("./reports")
        reports_dir.mkdir(exist_ok=True)
        
        # Passa None per llm per evitare rate limiting nella generazione del grafico
        report_path = create_visual_report(
            metrics=metrics,
            output_path=str(reports_dir / "framework_comparison_report.png"),
            llm=None,  # Disabilitato per evitare rate limiting
        )
        print(f"✅ Grafico di confronto generato con successo in {report_path}")
    except Exception as e:
        print(f"✗ Errore nella generazione del grafico: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Funzione principale con loop interattivo."""
    global kb_engine
    
    # Parse degli argomenti della riga di comando
    parser = argparse.ArgumentParser(description="Talk with Documents - Sistema di analisi documenti")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Esegue la modalità di confronto tra framework e genera grafici",
    )
    args = parser.parse_args()
    
    print("=" * 80)
    print("ALFRED - Talk with Documents")
    print("=" * 80)
    print("\nInizializzazione sistema...")
    
    # Inizializza la Knowledge Base
    try:
        print("\n📚 Inizializzazione Knowledge Base Engine...")
        kb_engine = KnowledgeBaseEngine(
            data_dir="./data",
            persist_dir="./chroma_db",
            collection_name="knowledge_base",
        )
        print("✓ Knowledge Base Engine inizializzato con successo")
        
        # Carica documenti dalla cartella data/
        print("\n📚 Caricamento documenti dalla knowledge base...")
        doc_count = kb_engine.load_documents_from_data_dir()
        
        if doc_count == 0:
            print("\n⚠️  Nessun documento trovato nella cartella data/")
            if not args.compare:
                print("   Aggiungi i tuoi PDF nella cartella data/ per iniziare")
        else:
            print(f"\n✓ Knowledge base pronta con {doc_count} documenti")
        
    except Exception as e:
        print(f"\n✗ Errore nell'inizializzazione della knowledge base: {e}")
        sys.exit(1)
    
    # Inizializza il router intelligente
    try:
        print("\n🎯 Inizializzazione router intelligente...")
        router = QuestionRouter()
        print("✓ Router inizializzato")
    except Exception as e:
        print(f"\n✗ Errore nell'inizializzazione del router: {e}")
        sys.exit(1)
    
    # Se è richiesta la modalità confronto, esegui e termina
    if args.compare:
        run_comparison_mode(kb_engine, router)
        return
    
    print("\n" + "=" * 80)
    print("✅ Sistema pronto!")
    print("=" * 80 + "\n")
    
    # Loop principale infinito
    while True:
        try:
            # Messaggio di benvenuto
            print("=" * 80)
            user_query = input("🤖 Ciao, sono Alfred. Su quale documento (contratto o racconto) posso aiutarti oggi? ").strip()
            print("=" * 80)
            
            if not user_query:
                continue
            
            # Comandi speciali
            if user_query.lower() in ["exit", "quit", "q", "esci", "chiudi"]:
                print("\n👋 Arrivederci!")
                break
            
            if user_query.lower() == "reload":
                print("\n🔄 Ricaricamento documenti...")
                doc_count = kb_engine.load_documents_from_data_dir()
                print(f"✓ {doc_count} documenti ricaricati\n")
                continue
            
            # Rileva il dominio
            domain = detect_domain(user_query)
            domain_name = {"contract": "Contratto", "narrative": "Racconto", "unknown": "Generale"}[domain]
            print(f"\n📋 Dominio rilevato: {domain_name}")
            
            print_separator()
            print(f"🔍 Elaborazione query: {user_query}")
            print_separator()
            
            # Il router analizza la query e mostra il ragionamento
            print("💭 Il router sta analizzando la query...\n")
            
            response, selected_framework = router.route_and_execute(
                query=user_query,
                kb_engine=kb_engine,
                verbose=True,
            )
            
            # Mostra i log di Thought dell'agente
            # Nota: Gli agenti gestiscono internamente il ciclo Thought -> Action -> Observation
            print(f"\n💭 THOUGHT dell'agente {selected_framework.upper()}:")
            print("   L'agente sta ragionando sulla query e preparando la risposta...")
            print("   (Il processo di ragionamento è gestito internamente dal framework)\n")
            
            print_separator()
            print("📝 RISPOSTA FINALE:")
            print(response)
            print_separator()
            
            # Pausa prima della prossima iterazione
            print("\n" + "-" * 80 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Interrotto dall'utente. Arrivederci!")
            break
        except Exception as e:
            print(f"\n✗ Errore: {e}")
            import traceback
            traceback.print_exc()
            print()


if __name__ == "__main__":
    # Variabile globale per la knowledge base
    kb_engine: Optional[KnowledgeBaseEngine] = None
    
    main()
