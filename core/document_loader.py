"""
Modulo per il caricamento di documenti PDF usando LlamaParse con fallback a SimpleDirectoryReader.
"""

import os
from typing import List, Optional
from pathlib import Path

from llama_index.core import SimpleDirectoryReader
from llama_parse import LlamaParse


class DocumentLoader:
    """
    Caricatore di documenti che usa LlamaParse per il parsing di PDF con SimpleDirectoryReader come fallback.
    
    LlamaParse offre una qualità di parsing superiore per PDF complessi, specialmente contratti
    e documenti narrativi, mentre SimpleDirectoryReader funge da fallback affidabile
    per documenti più semplici o quando LlamaParse non è disponibile.
    """
    
    def __init__(
        self,
        llama_cloud_api_key: Optional[str] = None,
        use_llamaparse: bool = True,
        parsing_instruction: Optional[str] = None,
    ):
        """
        Inizializza il DocumentLoader.
        
        Args:
            llama_cloud_api_key: Chiave API opzionale per LlamaParse. Se non fornita,
                proverà a recuperarla dalla variabile d'ambiente LLAMA_CLOUD_API_KEY.
            use_llamaparse: Se tentare di usare LlamaParse per primo. Default: True.
            parsing_instruction: Istruzione opzionale per LlamaParse per guidare
                il comportamento di parsing per tipi specifici di documenti (es. contratti, narrativa).
        """
        self.use_llamaparse = use_llamaparse
        self.parsing_instruction = parsing_instruction
        
        # Recupera la chiave API dal parametro o dalla variabile d'ambiente
        self.llama_cloud_api_key = llama_cloud_api_key or os.getenv("LLAMA_CLOUD_API_KEY")
        
        # Inizializza LlamaParse se la chiave API è disponibile
        self.llama_parser = None
        if self.use_llamaparse and self.llama_cloud_api_key:
            try:
                self.llama_parser = LlamaParse(
                    api_key=self.llama_cloud_api_key,
                    parsing_instruction=self.parsing_instruction,
                    result_type="markdown",  # Migliore per contratti e narrativa
                    verbose=True,
                )
            except Exception as e:
                print(f"Avviso: Impossibile inizializzare LlamaParse: {e}")
                self.llama_parser = None
    
    async def load_documents(
        self,
        file_path: Optional[str] = None,
        directory_path: Optional[str] = None,
    ) -> List:
        """
        Carica documenti da un file o una directory.
        
        Tenta di usare LlamaParse per i file PDF per primo, fa fallback a SimpleDirectoryReader
        se LlamaParse non è disponibile o fallisce.
        
        Args:
            file_path: Percorso a un singolo file PDF da caricare. Se fornito, directory_path viene ignorato.
            directory_path: Percorso a una directory contenente file PDF da caricare.
            
        Returns:
            Lista di oggetti Document da LlamaIndex.
            
        Raises:
            ValueError: Se né file_path né directory_path sono forniti.
            FileNotFoundError: Se il file o la directory specificati non esistono.
        """
        if not file_path and not directory_path:
            raise ValueError("Deve essere fornito file_path o directory_path")
        
        # Determina il percorso da processare
        if file_path:
            path = Path(file_path)
            if not path.exists():
                raise FileNotFoundError(f"File non trovato: {file_path}")
            is_directory = path.is_dir()
        else:
            path = Path(directory_path)
            if not path.exists():
                raise FileNotFoundError(f"Directory non trovata: {directory_path}")
            is_directory = True
        
        # Prova LlamaParse per primo se disponibile e abilitato
        if self.use_llamaparse and self.llama_parser:
            try:
                if is_directory:
                    # Per le directory, LlamaParse ha bisogno di file individuali
                    pdf_files = list(path.glob("*.pdf"))
                    if pdf_files:
                        documents = await self.llama_parser.aload_data(str(pdf_files[0]))
                        # Carica i file rimanenti
                        for pdf_file in pdf_files[1:]:
                            additional_docs = await self.llama_parser.aload_data(str(pdf_file))
                            documents.extend(additional_docs)
                        return documents
                else:
                    # Singolo file
                    if path.suffix.lower() == ".pdf":
                        return await self.llama_parser.aload_data(str(path))
            except Exception as e:
                print(f"Avviso: LlamaParse fallito, uso SimpleDirectoryReader come fallback: {e}")
        
        # Fallback a SimpleDirectoryReader
        if is_directory:
            reader = SimpleDirectoryReader(input_dir=str(path))
        else:
            reader = SimpleDirectoryReader(input_files=[str(path)])
        
        documents = reader.load_data()
        return documents
    
    def load_documents_sync(
        self,
        file_path: Optional[str] = None,
        directory_path: Optional[str] = None,
    ) -> List:
        """
        Versione sincrona di load_documents.
        
        Usa PyPDFLoader per estrarre correttamente il testo dai PDF.
        Se LlamaParse è disponibile, prova a usarlo in modo sincrono.
        
        Args:
            file_path: Percorso a un singolo file PDF da caricare. Se fornito, directory_path viene ignorato.
            directory_path: Percorso a una directory contenente file PDF da caricare.
            
        Returns:
            Lista di oggetti Document da LlamaIndex.
            
        Raises:
            ValueError: Se né file_path né directory_path sono forniti.
            FileNotFoundError: Se il file o la directory specificati non esistono.
        """
        if not file_path and not directory_path:
            raise ValueError("Deve essere fornito file_path o directory_path")

        if file_path:
            path = Path(file_path)
            if not path.exists():
                raise FileNotFoundError(f"File non trovato: {file_path}")
            is_directory = path.is_dir()
        else:
            path = Path(directory_path)
            if not path.exists():
                raise FileNotFoundError(f"Directory non trovata: {directory_path}")
            is_directory = True

        # Prova a usare PDFReader per estrarre correttamente il testo dai PDF
        try:
            from llama_index.readers.file import PDFReader
            from llama_index.core import Document
            
            if is_directory:
                pdf_files = list(path.glob("*.pdf"))
                if not pdf_files:
                    raise FileNotFoundError(f"Nessun file PDF trovato in {path}")
                
                reader = PDFReader()
                documents = []
                for pdf_file in pdf_files:
                    # PDFReader divide per pagina, uniamo tutto in un unico documento
                    file_docs = reader.load_data(file=pdf_file)
                    if file_docs:
                        # Unisci tutti i documenti del PDF in uno solo
                        combined_text = "\n\n".join([doc.text for doc in file_docs])
                        combined_metadata = file_docs[0].metadata.copy() if file_docs[0].metadata else {}
                        combined_metadata["file_name"] = pdf_file.name
                        combined_metadata["file_path"] = str(pdf_file)
                        combined_doc = Document(text=combined_text, metadata=combined_metadata)
                        documents.append(combined_doc)
                return documents
            else:
                if path.suffix.lower() != ".pdf":
                    raise ValueError(f"Il file {path} non è un PDF")
                
                reader = PDFReader()
                file_docs = reader.load_data(file=path)
                if file_docs:
                    # Unisci tutti i documenti del PDF in uno solo
                    combined_text = "\n\n".join([doc.text for doc in file_docs])
                    combined_metadata = file_docs[0].metadata.copy() if file_docs[0].metadata else {}
                    combined_metadata["file_name"] = path.name
                    combined_metadata["file_path"] = str(path)
                    combined_doc = Document(text=combined_text, metadata=combined_metadata)
                    return [combined_doc]
                return []
        except ImportError:
            # Fallback a SimpleDirectoryReader con configurazione migliore
            print("Avviso: PDFReader non disponibile, uso SimpleDirectoryReader")
            if is_directory:
                reader = SimpleDirectoryReader(
                    input_dir=str(path),
                    filename_as_id=True,
                )
            else:
                reader = SimpleDirectoryReader(
                    input_files=[str(path)],
                    filename_as_id=True,
                )
            return reader.load_data()
