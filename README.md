# Talk with Documents

Sistema di analisi intelligente per contratti e documenti narrativi basato su AI.

## Caratteristiche

- 🤖 **Agenti Multi-Architettura**: Supporta smolagents, LlamaIndex AgentWorkflow e LangGraph
- 📚 **Knowledge Base Persistente**: VectorStoreIndex con ChromaDB per memoria a lungo termine
- 🔄 **Loop di Ragionamento**: Thought -> Action -> Observation -> Final Answer
- 🎯 **Multi-Dominio**: Distingue automaticamente tra Contratti e Racconti
- 🔍 **Ricerca Semantica**: Ricerca avanzata nei documenti usando embeddings vettoriali

## Struttura del Progetto

```
talk_with_doc/
├── data/                  # Cartella per i PDF (contratti e racconti)
├── core/                  # Moduli core
│   ├── document_loader.py    # Caricamento PDF (LlamaParse + SimpleDirectoryReader)
│   ├── engine.py             # Knowledge Base Engine con VectorStoreIndex
│   ├── loader.py             # Configurazione embeddings HuggingFace
│   └── tools.py              # Tool per analisi documenti
├── agents/                # Agenti AI
│   ├── alfred_smol.py        # Agente smolagents (CodeAgent)
│   ├── alfred_llamaindex.py  # Agente LlamaIndex (AgentWorkflow)
│   └── alfred_langgraph.py   # Agente LangGraph (workflow ciclico)
├── main.py                # Punto di ingresso principale
└── requirements.txt       # Dipendenze Python
```

## Installazione

1. Clona il repository o scarica il progetto
2. Installa le dipendenze:
```bash
pip install -r requirements.txt
```

3. Configura le variabili d'ambiente creando un file `.env`:
```env
GROQ_API_KEY=your_groq_api_key
HF_TOKEN=your_hf_token  # Opzionale
LLAMA_CLOUD_API_KEY=your_llama_key  # Opzionale
```

Vedi `SETUP_ENV.md` per istruzioni dettagliate.

## Utilizzo

### 1. Aggiungi i tuoi documenti

Metti i tuoi PDF nella cartella `data/`:
- Contratti: file con nomi contenenti "contratto", "contract", "accordo", ecc.
- Racconti: file con nomi contenenti "racconto", "story", "narrativa", ecc.

### 2. Avvia l'applicazione

```bash
python main.py
```

### 3. Fai domande

L'applicazione ti permetterà di:
- Fare domande sui documenti nella knowledge base
- Vedere il processo di ragionamento dell'agente
- Ottenere risposte dettagliate e ragionate

**Esempi di domande:**
- "C'è una clausola di recesso in questo contratto?"
- "Quali sono i termini di pagamento?"
- "Chi sono i personaggi principali del racconto?"
- "Qual è la trama del primo capitolo?"

### 4. Comandi disponibili

- `exit` o `quit`: Esci dall'applicazione
- `reload`: Ricarica i documenti dalla cartella data/

## Loop di Ragionamento

L'agente segue il ciclo ReAct (Reasoning + Acting):

1. **THOUGHT**: L'agente analizza la richiesta e ragiona su come procedere
2. **ACTION**: Usa i tool disponibili (es. search_documents) per cercare informazioni
3. **OBSERVATION**: Legge e analizza i risultati recuperati
4. **FINAL ANSWER**: Elabora una risposta completa e ragionata

## Multi-Dominio

Il sistema rileva automaticamente il tipo di documento:

- **Contratti**: Tono formale e analitico, focus su clausole, scadenze, obblighi
- **Racconti**: Tono narrativo e descrittivo, focus su personaggi, trama, temi

## Architetture Agenti Disponibili

### 1. Alfred Smol (smolagents)
- CodeAgent con Groq
- Esegue codice Python per analisi avanzate
- Supporto per pandas e datetime

### 2. Alfred LlamaIndex (AgentWorkflow)
- Workflow basato su eventi
- Step: Retrieval -> Response Generation
- Persistenza con ChromaDB

### 3. Alfred LangGraph (Workflow Ciclico)
- Loop di validazione con auto-correzione
- Nodi: Search -> Validator -> (loop se necessario)
- ChatGroq per bassa latenza

## Sviluppo

### Aggiungere nuovi tool

I tool sono definiti in `core/tools.py` usando il decoratore `@tool` di smolagents.

### Modificare la Knowledge Base

La configurazione è in `core/engine.py`. Puoi modificare:
- Directory dei documenti (`data_dir`)
- Directory di persistenza (`persist_dir`)
- Modello di embedding
- Parametri di ricerca

## Note

- La knowledge base viene salvata in `./chroma_db/` per persistenza tra sessioni
- I documenti vengono indicizzati automaticamente all'avvio
- Il sistema supporta sia PDF semplici che complessi (con LlamaParse)

## Licenza

Marco Vincenzo Parisi, Valerio Romanazzi 
