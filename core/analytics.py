"""
Modulo analytics per generare report visivi e grafici di confronto tra framework.

Genera grafici professionali per analizzare le performance e la qualità
dei diversi framework agentici utilizzati nel sistema.
"""

import os
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime
import json

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import numpy as np

# Configurazione stile moderno e pulito per presentazioni aziendali
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.2)
plt.rcParams["figure.figsize"] = (16, 10)
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10


class FrameworkMetrics:
    """
    Classe per tracciare le metriche di performance dei framework.
    """
    
    def __init__(self):
        """Inizializza il tracker delle metriche."""
        self.metrics: Dict[str, List[Dict[str, Any]]] = {
            "smolagents": [],
            "llamaindex": [],
            "langgraph": [],
        }
    
    def add_metric(
        self,
        framework: str,
        latency: float,
        thought_steps: int,
        accuracy: Optional[float] = None,
        completeness: Optional[float] = None,
        query: Optional[str] = None,
    ):
        """
        Aggiunge una metrica per un framework.
        
        Args:
            framework: Nome del framework ("smolagents", "llamaindex", "langgraph").
            latency: Tempo di risposta in secondi.
            thought_steps: Numero di passi di ragionamento (Thought).
            accuracy: Accuratezza della risposta (0-1). Opzionale.
            completeness: Completezza della risposta (0-1). Opzionale.
            query: Query originale. Opzionale.
        """
        if framework not in self.metrics:
            self.metrics[framework] = []
        
        metric = {
            "timestamp": datetime.now().isoformat(),
            "latency": latency,
            "thought_steps": thought_steps,
            "accuracy": accuracy,
            "completeness": completeness,
            "query": query,
        }
        
        self.metrics[framework].append(metric)
    
    def get_average_metrics(self) -> Dict[str, Dict[str, float]]:
        """
        Calcola le metriche medie per ogni framework.
        
        Returns:
            Dizionario con metriche medie per framework.
        """
        averages = {}
        
        for framework, metrics_list in self.metrics.items():
            if not metrics_list:
                averages[framework] = {
                    "avg_latency": 0.0,
                    "avg_thought_steps": 0.0,
                    "avg_accuracy": 0.0,
                    "avg_completeness": 0.0,
                }
                continue
            
            avg_latency = sum(m["latency"] for m in metrics_list) / len(metrics_list)
            avg_thought_steps = sum(m["thought_steps"] for m in metrics_list) / len(metrics_list)
            
            accuracy_values = [m["accuracy"] for m in metrics_list if m["accuracy"] is not None]
            completeness_values = [m["completeness"] for m in metrics_list if m["completeness"] is not None]
            
            avg_accuracy = sum(accuracy_values) / len(accuracy_values) if accuracy_values else 0.0
            avg_completeness = sum(completeness_values) / len(completeness_values) if completeness_values else 0.0
            
            averages[framework] = {
                "avg_latency": avg_latency,
                "avg_thought_steps": avg_thought_steps,
                "avg_accuracy": avg_accuracy,
                "avg_completeness": avg_completeness,
            }
        
        return averages


def evaluate_response_quality(
    query: str,
    response: str,
    llm,
) -> Dict[str, float]:
    """
    Valuta la qualità di una risposta usando LLM-as-a-judge.
    
    Args:
        query: Query originale dell'utente.
        response: Risposta generata dall'agente.
        llm: Istanza del LLM per la valutazione.
        
    Returns:
        Dizionario con 'accuracy' e 'completeness' (valori 0-1).
    """
    evaluation_prompt = f"""Sei un giudice esperto che valuta la qualità delle risposte AI.

QUERY ORIGINALE: {query}

RISPOSTA GENERATA: {response}

Compito:
Valuta questa risposta su due dimensioni:

1. ACCURATEZZA (0-1): La risposta è corretta e precisa?
   - 1.0: Completamente accurata, informazioni corrette
   - 0.5: Parzialmente accurata, alcuni errori minori
   - 0.0: Inaccurata, informazioni errate o fuorvianti

2. COMPLETEZZA (0-1): La risposta copre tutti gli aspetti della query?
   - 1.0: Completa, tutti gli aspetti coperti
   - 0.5: Parziale, alcuni aspetti mancanti
   - 0.0: Incompleta, molti aspetti mancanti

Rispondi SOLO in formato JSON:
{{
    "accuracy": 0.0-1.0,
    "completeness": 0.0-1.0,
    "reasoning": "breve spiegazione"
}}"""

    try:
        from langchain_core.messages import SystemMessage, HumanMessage
        
        messages = [
            SystemMessage(content="Sei un giudice esperto. Rispondi sempre in formato JSON valido."),
            HumanMessage(content=evaluation_prompt),
        ]
        
        eval_response = llm.invoke(messages)
        eval_text = eval_response.content.strip() if hasattr(eval_response, "content") else str(eval_response)
        
        # Parse JSON
        import json
        if "{" in eval_text:
            json_start = eval_text.find("{")
            json_end = eval_text.rfind("}") + 1
            json_str = eval_text[json_start:json_end]
            parsed = json.loads(json_str)
            
            accuracy = float(parsed.get("accuracy", 0.5))
            completeness = float(parsed.get("completeness", 0.5))
            
            return {
                "accuracy": max(0.0, min(1.0, accuracy)),
                "completeness": max(0.0, min(1.0, completeness)),
            }
    except Exception as e:
        print(f"⚠️  Errore nella valutazione LLM-as-a-judge: {e}")
        # Valori di default
        return {"accuracy": 0.5, "completeness": 0.5}
    
    return {"accuracy": 0.5, "completeness": 0.5}


def create_visual_report(
    metrics: FrameworkMetrics,
    output_path: str = "./reports/framework_comparison_report.png",
    llm=None,
) -> str:
    """
    Crea un report visivo con grafici di confronto tra framework.
    
    Genera tre grafici:
    1. Bar Chart dei Tempi: Confronto latenza tra framework
    2. Bar Chart del Ragionamento: Numero di passi Thought
    3. Radar Chart della Qualità: Accuratezza e Completezza
    
    Args:
        metrics: Istanza di FrameworkMetrics con i dati.
        output_path: Percorso dove salvare il report. Default: ./reports/framework_comparison_report.png
        llm: LLM per valutare qualità se non già presente nelle metriche.
        
    Returns:
        Percorso del file salvato.
    """
    # Crea la directory se non esiste
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Calcola le metriche medie
    averages = metrics.get_average_metrics()
    
    # Prepara i dati per i grafici
    frameworks = ["smolagents", "llamaindex", "langgraph"]
    framework_labels = ["🤖 SMOLAGENTS", "📚 LLAMAINDEX", "🔄 LANGGRAPH"]
    
    latencies = [averages[f]["avg_latency"] for f in frameworks]
    thought_steps = [averages[f]["avg_thought_steps"] for f in frameworks]
    accuracies = [averages[f]["avg_accuracy"] for f in frameworks]
    completenesses = [averages[f]["avg_completeness"] for f in frameworks]
    
    # Crea la figura con subplot
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    # Colori per i framework
    colors = ["#3498db", "#e74c3c", "#2ecc71"]  # Blu, Rosso, Verde
    
    # 1. Bar Chart dei Tempi (Latenza)
    ax1 = fig.add_subplot(gs[0, 0])
    bars1 = ax1.bar(
        framework_labels,
        latencies,
        color=colors,
        alpha=0.8,
        edgecolor="black",
        linewidth=1.5,
    )
    ax1.set_ylabel("Tempo di Risposta (secondi)", fontweight="bold")
    ax1.set_title("Confronto Latenza tra Framework", fontsize=16, fontweight="bold", pad=20)
    ax1.grid(axis="y", alpha=0.3, linestyle="--")
    
    # Aggiungi valori sulle barre
    for bar, latency in zip(bars1, latencies):
        height = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{latency:.2f}s",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=11,
        )
    
    # 2. Bar Chart del Ragionamento (Thought Steps)
    ax2 = fig.add_subplot(gs[0, 1])
    bars2 = ax2.bar(
        framework_labels,
        thought_steps,
        color=colors,
        alpha=0.8,
        edgecolor="black",
        linewidth=1.5,
    )
    ax2.set_ylabel("Numero di Passi Thought", fontweight="bold")
    ax2.set_title("Confronto Passi di Ragionamento", fontsize=16, fontweight="bold", pad=20)
    ax2.grid(axis="y", alpha=0.3, linestyle="--")
    
    # Aggiungi valori sulle barre
    for bar, steps in zip(bars2, thought_steps):
        height = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{steps:.1f}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=11,
        )
    
    # 3. Radar Chart della Qualità
    ax3 = fig.add_subplot(gs[1, :], projection="polar")
    
    # Prepara i dati per il radar chart
    categories = ["Accuratezza", "Completezza"]
    num_vars = len(categories)
    
    # Angoli per ogni categoria
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # Chiudi il cerchio
    
    # Disegna il radar chart per ogni framework
    for i, (framework, label) in enumerate(zip(frameworks, framework_labels)):
        values = [accuracies[i], completenesses[i]]
        values += values[:1]  # Chiudi il cerchio
        
        ax3.plot(angles, values, "o-", linewidth=2, label=label, color=colors[i])
        ax3.fill(angles, values, alpha=0.25, color=colors[i])
    
    # Configura il radar chart
    ax3.set_xticks(angles[:-1])
    ax3.set_xticklabels(categories, fontsize=12, fontweight="bold")
    ax3.set_ylim(0, 1)
    ax3.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax3.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=10)
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.set_title("Confronto Qualità: Accuratezza e Completezza", fontsize=16, fontweight="bold", pad=30)
    ax3.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=11)
    
    # Titolo generale
    fig.suptitle(
        "Report di Confronto Framework - Talk with Documents",
        fontsize=20,
        fontweight="bold",
        y=0.98,
    )
    
    # Aggiungi timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fig.text(0.5, 0.02, f"Generato il: {timestamp}", ha="center", fontsize=9, style="italic")
    
    # Salva il grafico
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    
    return output_path


def create_comparison_table(metrics: FrameworkMetrics) -> str:
    """
    Crea una tabella testuale di confronto tra framework.
    
    Args:
        metrics: Istanza di FrameworkMetrics con i dati.
        
    Returns:
        Stringa formattata con la tabella.
    """
    averages = metrics.get_average_metrics()
    
    table = "\n" + "=" * 100 + "\n"
    table += "📊 TABELLA DI CONFRONTO FRAMEWORK\n"
    table += "=" * 100 + "\n\n"
    table += f"{'Framework':<20} {'Latenza (s)':<15} {'Thought Steps':<15} {'Accuratezza':<15} {'Completezza':<15}\n"
    table += "-" * 100 + "\n"
    
    framework_labels = {
        "smolagents": "🤖 SMOLAGENTS",
        "llamaindex": "📚 LLAMAINDEX",
        "langgraph": "🔄 LANGGRAPH",
    }
    
    for framework in ["smolagents", "llamaindex", "langgraph"]:
        avg = averages[framework]
        label = framework_labels[framework]
        table += f"{label:<20} {avg['avg_latency']:<15.2f} {avg['avg_thought_steps']:<15.1f} "
        table += f"{avg['avg_accuracy']:<15.2f} {avg['avg_completeness']:<15.2f}\n"
    
    table += "=" * 100 + "\n"
    
    return table
