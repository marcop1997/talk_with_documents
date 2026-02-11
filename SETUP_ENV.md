# Configurazione File .env

## Creazione del file .env

Crea un file chiamato `.env` nella directory root del progetto con il seguente contenuto:

```env
# Groq API Key (obbligatoria)
# Ottieni la chiave da: https://console.groq.com/keys
GROQ_API_KEY=your_groq_api_key_here

# Langfuse API Keys (opzionali - solo se vuoi abilitare il tracing)
# Ottieni le chiavi da: https://cloud.langfuse.com
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key_here
LANGFUSE_SECRET_KEY=your_langfuse_secret_key_here
LANGFUSE_HOST=https://cloud.langfuse.com

# LlamaParse API Key (opzionale - per parsing avanzato PDF)
# Ottieni la chiave da: https://cloud.llamaindex.ai
LLAMA_CLOUD_API_KEY=your_llama_cloud_api_key_here

# HuggingFace Token (opzionale ma consigliato)
# Ottieni il token da: https://huggingface.co/settings/tokens
HF_TOKEN=your_huggingface_token_here
```

## Chiavi API necessarie

### ✅ Groq API Key (OBBLIGATORIA)
- **Stato**: ⚠️ **DA CONFIGURARE**
- **Dove ottenerla**: https://console.groq.com/keys
- **Nota**: Sostituisci `your_groq_api_key_here` nel file .env con la tua chiave API reale

### ⚠️ Langfuse API Keys (OPZIONALE)
- **Quando serve**: Solo se vuoi abilitare il tracing dei passi di ragionamento dell'agente
- **Dove ottenerle**: 
  1. Vai su https://cloud.langfuse.com
  2. Crea un account o accedi
  3. Vai su Settings > API Keys
  4. Crea una nuova API key o usa quelle esistenti
  5. Copia `Public Key` e `Secret Key`
- **Cosa inserire nel .env**:
  - `LANGFUSE_PUBLIC_KEY`: La tua public key
  - `LANGFUSE_SECRET_KEY`: La tua secret key
  - `LANGFUSE_HOST`: Lascia il default `https://cloud.langfuse.com` (o usa il tuo host self-hosted)

### ⚠️ LlamaParse API Key (OPZIONALE)
- **Quando serve**: Solo se vuoi usare il parsing avanzato di PDF con LlamaParse invece del fallback SimpleDirectoryReader
- **Dove ottenerla**: 
  1. Vai su https://cloud.llamaindex.ai
  2. Crea un account o accedi
  3. Vai su API Keys
  4. Crea una nuova API key
  5. Copia la chiave
- **Cosa inserire nel .env**:
  - `LLAMA_CLOUD_API_KEY`: La tua API key di LlamaParse

### ⚠️ HuggingFace Token (OPZIONALE ma CONSIGLIATO)
- **Quando serve**: 
  - Per caricare modelli di embedding privati o che richiedono accettazione dei termini (es. alcuni modelli BGE)
  - Per caricare tool remoti dall'HuggingFace Hub tramite `load_tool()` in smolagents
  - Se vuoi usare `InferenceClientModel` come fallback a Groq
- **Dove ottenerlo**: 
  1. Vai su https://huggingface.co/settings/tokens
  2. Accedi con il tuo account HuggingFace
  3. Crea un nuovo token (tipo "Read" è sufficiente per la maggior parte dei casi)
  4. Copia il token
- **Cosa inserire nel .env**:
  - `HF_TOKEN`: Il tuo token HuggingFace (inizia con `hf_...`)
- **Nota**: Il token viene automaticamente configurato all'avvio dell'applicazione tramite `huggingface_hub.login()`

## Verifica della configurazione

Dopo aver creato il file `.env`, puoi verificare che tutto funzioni:

```python
from agents import AlfredAgent

# L'agente caricherà automaticamente le variabili dal file .env
agent = AlfredAgent()

# Se non ci sono errori, la configurazione è corretta!
```

## Note di sicurezza

⚠️ **IMPORTANTE**: Il file `.env` è già incluso nel `.gitignore` e NON verrà committato su Git.
Non condividere mai le tue chiavi API pubblicamente!
