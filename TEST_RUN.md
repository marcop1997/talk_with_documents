# Guida al Test del Sistema

## ✅ Stato Preparazione

- ✅ Venv creato e dipendenze installate
- ✅ File tools.py corretto (rimosso async dai decoratori @tool)
- ✅ Import GroqEmbedding corretti (sostituiti con HuggingFaceEmbedding)
- ✅ 6 PDF trovati nella cartella data/

## 🚀 Come Testare

### 1. Verifica File .env

Assicurati di avere un file `.env` nella root con:
```env
GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=your_hf_token_here  # Opzionale
LLAMA_CLOUD_API_KEY=your_llama_key_here  # Opzionale
```

### 2. Avvia il Sistema

**Modalità Interattiva:**
```powershell
cd c:\Users\A1182apulia\Desktop\talk_with_doc
.\venv\Scripts\Activate.ps1
python main.py
```

**Modalità Confronto (genera grafici):**
```powershell
python main.py --compare
```

### 3. Test Consigliati

1. **Test Base**: Chiedi "Quali sono i termini di pagamento?"
2. **Test Router**: Prova query diverse per vedere quale framework viene scelto
3. **Test Multi-Dominio**: Prova query su contratti e racconti

### 4. Possibili Errori e Soluzioni

**Errore: "GROQ_API_KEY deve essere fornita"**
- Soluzione: Crea il file `.env` con la tua chiave API

**Errore: "No module named 'llama_index.embeddings.groq'"**
- ✅ Risolto: Ora usa HuggingFaceEmbedding

**Avviso encoding 'charmap'**
- Non critico: È solo un problema di visualizzazione del carattere ✓ in PowerShell

## 📊 Documenti Disponibili

Trovati 6 PDF nella cartella data/:
- Contratto_Simulato_Luce_1.pdf
- Contratto_Simulato_Gas_2.pdf
- Contratto_Simulato_Dual_3.pdf
- Contratto_Legit_Luce_1.pdf
- Contratto_Legit_Gas_2.pdf
- Contratto_Legit_Dual_3.pdf

Il sistema li indicizzerà automaticamente all'avvio!
