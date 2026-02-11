"""
Modulo tools per analisi documenti, generazione riassunti ed estrazione metadati.
"""

import re
from typing import Optional, Dict, List, Any
from datetime import datetime
from smolagents import tool


@tool
def contract_analyzer(query: str, doc_type: str) -> str:
    """
    Analizza contratti e documenti narrativi per estrarre clausole specifiche e informazioni
    basandosi su una query in linguaggio naturale. Questo tool è progettato per lavorare con
    contratti legali, accordi e documenti narrativi per trovare sezioni, clausole o informazioni rilevanti.
    
    Il tool esegue ricerca semantica ed estrazione sul contenuto del documento per identificare
    clausole che corrispondono all'intento della query. È particolarmente efficace per:
    - Trovare clausole contrattuali specifiche (es. risoluzione, pagamento, responsabilità)
    - Estrarre obblighi e diritti delle parti
    - Identificare termini e condizioni chiave
    - Localizzare elementi narrativi nei documenti di tipo storia
    
    Args:
        query: Una query in linguaggio naturale che descrive quale clausola o informazione estrarre.
               Esempi: "Quali sono le condizioni di risoluzione?", "Trova i termini di pagamento",
               "Estrai le limitazioni di responsabilità", "Cosa succede in caso di violazione?",
               "Trova la motivazione del personaggio principale nel capitolo 3".
               La query dovrebbe essere specifica e descrittiva per ottenere i migliori risultati.
               
        doc_type: Il tipo di documento da analizzare. Aiuta il tool ad applicare
                  strategie di parsing appropriate. Valori validi:
                  - "contract": Per contratti legali, accordi, termini di servizio
                  - "narrative": Per storie, romanzi, script, contenuti narrativi
                  - "mixed": Per documenti contenenti sia elementi contrattuali che narrativi
                  - "general": Per tipi di documento non specificati (comportamento di default)
                  
    Returns:
        Una stringa contenente la/e clausola/e estratta/e o le informazioni corrispondenti alla query.
        La risposta include l'estratto di testo rilevante, il contesto e qualsiasi metadato
        associato (es. numeri di sezione, riferimenti a pagine se disponibili).
        Se non vengono trovate informazioni corrispondenti, restituisce un messaggio che lo indica.
        
    Raises:
        ValueError: Se doc_type non è uno dei valori validi.
        RuntimeError: Se l'analisi del documento fallisce per errori di elaborazione.
        
    Example:
        >>> result = await contract_analyzer(
        ...     query="Quali sono i termini di pagamento e le scadenze?",
        ...     doc_type="contract"
        ... )
        >>> print(result)
        "Termini di Pagamento: Tutte le fatture sono dovute entro 30 giorni dalla ricezione..."
    """
    # Questa è un'implementazione placeholder
    # In un'implementazione reale, questo userebbe il query engine di LlamaIndex
    # o ricerca semantica simile per estrarre clausole rilevanti
    
    valid_doc_types = ["contract", "narrative", "mixed", "general"]
    if doc_type not in valid_doc_types:
        raise ValueError(
            f"doc_type non valido: {doc_type}. Deve essere uno di {valid_doc_types}"
        )
    
    # Placeholder: In un'implementazione reale, questo interrogherebbe l'indice dei documenti
    # Per ora, restituisce una risposta strutturata che indica che il tool è stato chiamato
    return f"""
    Risultato Analisi Contratto:
    Query: {query}
    Tipo Documento: {doc_type}
    
    [Questo è un placeholder. In produzione, questo restituirebbe le clausole estratte
    corrispondenti alla query dai documenti caricati usando ricerca semantica.]
    """


@tool
def summary_generator(text: str) -> str:
    """
    Genera riassunti esecutivi e panoramiche concise del contenuto del documento.
    Questo tool è ottimizzato per creare riassunti di contratti e documenti narrativi,
    estraendo punti chiave, temi principali e informazioni critiche.
    
    Il tool analizza il testo in input e produce un riassunto strutturato che include:
    - Punti chiave e idee principali
    - Date importanti, scadenze e milestone
    - Parti principali o personaggi coinvolti
    - Termini critici, condizioni o punti della trama
    - Struttura e organizzazione complessiva del documento
    
    Per i contratti, il riassunto si concentra su obblighi, diritti, termini e condizioni.
    Per la narrativa, si concentra su trama, personaggi, temi e struttura narrativa.
    
    Args:
        text: Il contenuto testuale da riassumere. Può essere:
              - Testo completo del documento (per riassunti completi del documento)
              - Una sezione o capitolo specifico (per riassunti di sezione)
              - Paragrafi o pagine multiple (per riassunti parziali)
              Il testo dovrebbe essere fornito come una singola stringa, con paragrafi
              separati da newline o formattazione appropriata.
              
    Returns:
        Una stringa contenente il riassunto esecutivo. Il riassunto è strutturato con:
        - Un paragrafo di panoramica breve
        - Punti chiave in formato elenco puntato o numerato
        - Dettagli importanti (date, parti, termini)
        - Informazioni critiche evidenziate
        La lunghezza del riassunto è proporzionale al testo in input ma ottimizzata
        per concisione mantenendo le informazioni essenziali.
        
    Raises:
        ValueError: Se il testo è vuoto o None.
        RuntimeError: Se la generazione del riassunto fallisce per errori di elaborazione.
        
    Example:
        >>> summary = await summary_generator(
        ...     text="Questo accordo è stipulato tra Azienda A e Azienda B..."
        ... )
        >>> print(summary)
        "Riassunto Esecutivo:
        Questo contratto stabilisce un accordo di servizio tra Azienda A e Azienda B.
        Punti Chiave:
        - Periodo di servizio: 12 mesi a partire dal 1 gennaio 2024
        - Pagamento: €50.000 mensili
        - Risoluzione: richiesto preavviso di 30 giorni..."
    """
    if not text or not text.strip():
        raise ValueError("Il testo in input non può essere vuoto")
    
    # Placeholder: In un'implementazione reale, questo userebbe un LLM o modello di summarization
    # per generare il riassunto. Per ora, restituisce una risposta placeholder strutturata
    
    # Conteggio parole base per dimostrazione
    word_count = len(text.split())
    
    return f"""
    Riassunto Esecutivo:
    
    [Questo è un placeholder. In produzione, questo genererebbe un riassunto completo
    usando summarization basata su LLM.]
    
    Lunghezza testo input: {word_count} parole
    Il riassunto includerebbe: punti chiave, date importanti, parti principali e termini critici.
    """


@tool
def metadata_extractor() -> Dict[str, Any]:
    """
    Estrae metadati strutturati dai documenti, focalizzandosi su contratti e documenti narrativi.
    Questo tool identifica ed estrae elementi di metadati chiave inclusi date, parti contraenti,
    scadenze, struttura del documento e altre informazioni rilevanti.
    
    Il tool esegue estrazione completa di metadati includendo:
    - Date: Date del contratto, date di efficacia, date di scadenza, scadenze, milestone
    - Parti: Parti contraenti, firmatari, entità coinvolte, personaggi (per narrativa)
    - Scadenze: Scadenze di pagamento, date di consegna, date di rinnovo, date di scadenza
    - Struttura documento: Sezioni, capitoli, numeri di pagina, indice
    - Informazioni finanziarie: Importi, valute, termini di pagamento (per contratti)
    - Elementi narrativi: Titoli dei capitoli, nomi dei personaggi, luoghi, periodi temporali (per narrativa)
    
    L'estrazione viene eseguita sui documenti attualmente caricati nell'indice dei documenti.
    Questo tool dovrebbe essere chiamato dopo che i documenti sono stati caricati usando DocumentLoader.
    
    Args:
        Nessuno. Questo tool opera sul contesto dei documenti attualmente caricati.
        I documenti dovrebbero essere caricati prima di chiamare questo tool usando DocumentLoader.
        
    Returns:
        Un dizionario contenente i metadati estratti organizzati per categoria:
        {
            "dates": {
                "contract_date": "YYYY-MM-DD" o None,
                "effective_date": "YYYY-MM-DD" o None,
                "expiration_date": "YYYY-MM-DD" o None,
                "deadlines": ["YYYY-MM-DD", ...],
                "other_dates": ["YYYY-MM-DD", ...]
            },
            "parties": {
                "contracting_parties": ["Nome Parte 1", "Nome Parte 2", ...],
                "signatories": ["Nome 1", "Nome 2", ...],
                "entities": ["Nome Entità 1", ...]
            },
            "deadlines": {
                "payment_deadlines": ["YYYY-MM-DD", ...],
                "delivery_deadlines": ["YYYY-MM-DD", ...],
                "renewal_deadlines": ["YYYY-MM-DD", ...],
                "other_deadlines": ["YYYY-MM-DD", ...]
            },
            "document_structure": {
                "sections": ["Sezione 1", "Sezione 2", ...],
                "chapters": ["Capitolo 1", ...],
                "total_pages": int o None,
                "has_table_of_contents": bool
            },
            "financial_info": {
                "amounts": ["€X.XXX", ...],
                "currencies": ["EUR", ...],
                "payment_terms": "descrizione" o None
            },
            "narrative_elements": {
                "chapter_titles": ["Capitolo 1: Titolo", ...],
                "character_names": ["Personaggio 1", ...],
                "locations": ["Luogo 1", ...],
                "time_periods": ["Periodo 1", ...]
            }
        }
        
        Tutti i campi sono opzionali e saranno None o liste vuote se non trovati.
        
    Raises:
        RuntimeError: Se nessun documento è caricato o se l'estrazione fallisce.
        ValueError: Se l'elaborazione del documento incontra dati non validi.
        
    Example:
        >>> metadata = await metadata_extractor()
        >>> print(metadata["dates"]["contract_date"])
        "2024-01-15"
        >>> print(metadata["parties"]["contracting_parties"])
        ["Azienda Acme", "Soluzioni Tech S.r.l."]
    """
    # Placeholder: In un'implementazione reale, questo:
    # 1. Accederebbe ai documenti caricati dall'indice dei documenti
    # 2. Userebbe pattern regex, modelli NER o estrazione LLM per trovare metadati
    # 3. Strutturerebbe e restituirebbe le informazioni estratte
    
    # Esempio base di pattern matching per date (semplificato)
    date_patterns = [
        r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',  # MM/DD/YYYY o DD/MM/YYYY
        r'\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b',   # YYYY-MM-DD
        r'\b(?:gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|dicembre)\s+\d{1,2},?\s+\d{4}\b',  # Mese DD, YYYY
    ]
    
    return {
        "dates": {
            "contract_date": None,
            "effective_date": None,
            "expiration_date": None,
            "deadlines": [],
            "other_dates": []
        },
        "parties": {
            "contracting_parties": [],
            "signatories": [],
            "entities": []
        },
        "deadlines": {
            "payment_deadlines": [],
            "delivery_deadlines": [],
            "renewal_deadlines": [],
            "other_deadlines": []
        },
        "document_structure": {
            "sections": [],
            "chapters": [],
            "total_pages": None,
            "has_table_of_contents": False
        },
        "financial_info": {
            "amounts": [],
            "currencies": [],
            "payment_terms": None
        },
        "narrative_elements": {
            "chapter_titles": [],
            "character_names": [],
            "locations": [],
            "time_periods": []
        }
    }
