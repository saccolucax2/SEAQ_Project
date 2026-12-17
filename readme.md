# Automazione di Policy-as-Code con Small Language Models (SLM) Locali

**Progetto di Evoluzione e Qualità del Software**  
*Replication Study basato su Graph RAG, validazione OPA/Rego in locale e valutazione non-funzionale (Latenza, Footprint Hardware e Software Carbon Intensity).*

---

## Panoramica

Questo repository implementa un **testbed locale, isolato e riproducibile** che replica lo studio IEEE *"Leveraging Architectural Context in LLM-based Access Control Policy Generation for Microservices"* (Önal et al., IEEE SSE 2026), spostando il paradigma dai modelli commerciali in cloud (GPT-4, Gemini, Codestral, DeepSeek) a **Small Language Models (SLM) eseguiti al 100% in locale** su CPU tramite Ollama.

L'obiettivo del progetto è rispondere a due domande di ricerca:
* **RQ1 (Efficacia Funzionale):** In che misura gli SLM locali quantizzati (`Q4_K_M`), supportati da Graph RAG e repair loop con `opa check`, riescono a eguagliare la validità sintattica e semantica dei grandi LLM cloud nella generazione di policy Rego?
* **RQ2 (Efficienza e Sostenibilità Non-Funzionale):** Quali sono i trade-off operativi (latenza end-to-end, throughput in TPS, consumo RAM, energia CPU via RAPL e **Software Carbon Intensity — SCI**) dell'inferenza locale applicata all'auditing continuo DevSecOps?

---

## Architettura del Testbed

Lo stack è interamente containerizzato tramite Docker Compose e composto da quattro moduli principali:

1. **Knowledge Graph (`pac-neo4j`):** Neo4j 5 Community popola i 6 casi studio a microservizi (*E-commerce, Employee, Logistics, Healthcare, Social Media, Online Education*) con nodi `Client`, `Gateway`, `Service`, `EventBus` e relativi metadati HTTP/auth.
2. **Local Graph RAG & Context Builder (`src/graph_context.py`, `src/local_rag.py`):** estrae *actor, action, target* e *policy type* dall'intento in linguaggio naturale, esegue query Cypher multi-hop su Neo4j e recupera documentazione OPA ed esempi few-shot tramite indici **FAISS locali** (`sentence-transformers/all-MiniLM-L6-v2` su CPU, zero chiamate cloud).
3. **SLM Local Engine & Repair Loop (`src/slm_client.py`, `src/pipeline.py`):** esegue l'inferenza locale via API nativa di Ollama (`temperature=0.0`, `num_ctx=8192`), valida la policy con **OPA v1.0.0** (`opa check`) e, in caso di errore, avvia fino a 3 iterazioni di auto-riparazione.
4. **Telemetry Layer (`src/telemetry.py`, `src/benchmark_runner.py`):** monitora in tempo reale CPU% e picco RAM del container `pac-ollama` via Docker socket e misura il consumo energetico reale su CPU tramite **CodeCarbon (RAPL)** per calcolare la Software Carbon Intensity:
   $$\text{SCI} = \frac{(E \cdot I) + M}{R}$$
   dove $E$ è l'energia consumata ($\text{kWh}$), $I$ l'intensità carbonica della rete elettrica italiana ($\text{ITA}$), $M$ le emissioni incorporate allocate al tempo di esecuzione e $R = 1$ policy generata.

---

## Struttura del Repository

```text
.
├── docker-compose.yml              # Stack Neo4j + Ollama + Orchestrator
├── Dockerfile.orchestrator         # Immagine Python 3.11 + OPA v1.0.0
├── requirements.txt                # Dipendenze Python
├── src/
│   ├── slm_client.py               # Client Ollama (/api/chat) con metriche TPS e tempi
│   ├── local_rag.py                # Costruzione e query indici FAISS locali
│   ├── graph_context.py            # Popolamento Neo4j e Graph Context Retrieval
│   ├── pipeline.py                 # Pipeline end-to-end + opa check + repair loop
│   ├── telemetry.py                # Monitoraggio Docker Stats + CodeCarbon + SCI
│   ├── benchmark_runner.py         # Esecuzione automatica 90 test (con warm-up e resume)
│   └── analyze_results.py          # Generazione tabelle CSV e grafici PNG (RQ1 + RQ2)
└── results/
    ├── benchmark_results.csv       # Dataset completo delle 90 esecuzioni
    ├── semantic_evaluation_sheet_completed.xlsx  # Valutazione semantica manuale
    └── analysis/                   # Tabelle riassuntive e 5 grafici PNG
```

---

## Come Riprodurre l'Esperimento

### 1. Prerequisiti e Replication Package Originale
* Docker e Docker Compose v2 su Linux (CPU x86\_64; supporto RAPL opzionale in `/sys/class/powercap`).
* Scaricare il replication package del paper originale da [Figshare](https://figshare.com/s/361b55a51174789f9df3) ed estrarlo in `./replication_package/`.

### 2. Avvio dello Stack e Download dei Modelli
```bash
docker compose up -d --build

docker exec -it pac-ollama ollama pull qwen2.5-coder:7b
docker exec -it pac-ollama ollama pull llama3.1:8b
docker exec -it pac-ollama ollama pull qwen2.5-coder:3b
```

### 3. Popolamento Knowledge Graph ed Esecuzione del Benchmark
```bash
# Popola Neo4j con i 6 casi studio
docker exec -it pac-orchestrator python /workspace/src/graph_context.py

# Lancia il benchmark completo (3 modelli x 6 app x 5 richieste = 90 esecuzioni)
docker exec -it pac-orchestrator python -u /workspace/src/benchmark_runner.py \
  --models qwen2.5-coder:7b llama3.1:8b qwen2.5-coder:3b \
  --output /workspace/results/benchmark_results.csv
```

### 4. Analisi e Generazione Grafici
```bash
docker exec -it pac-orchestrator python /workspace/src/analyze_results.py \
  --csv /workspace/results/benchmark_results.csv \
  --semantic /workspace/results/semantic_evaluation_sheet_completed.xlsx \
  --outdir /workspace/results/analysis
```

---

## Sintesi dei Risultati (90 Esecuzioni su CPU)

| Modello (`Q4_K_M`) | Validità Sintattica | Correttezza Semantica | Latenza E2E Media | TPS Medio | RAM Mediana (Steady-State) | SCI / Policy Corretta |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen2.5-coder:7b`** | **100.0%** (30/30) | **90.0%** (27/30) | 87.1 s | 4.38 | 6.7 GB | **0.415 $\text{gCO}_2\text{eq}$** |
| **`llama3.1:8b`** | 90.0% (27/30) | 56.7% (17/30) | 108.3 s | 3.67 | 9.9 GB | 0.819 $\text{gCO}_2\text{eq}$ |
| **`qwen2.5-coder:3b`** | 83.3% (25/30) | 46.7% (14/30) | **42.5 s** | **9.54** | **3.5 GB** | **0.393 $\text{gCO}_2\text{eq}$** |
| *IEEE Cloud Baseline (4 LLM)* | *98.3% post-repair* | *~60%–75% (per dominio)* | *—* | *—* | *Cloud* | *—* |

### Evidenze Principali
* **Specializzazione batte dimensione:** `qwen2.5-coder:7b` domina `llama3.1:8b` su ogni metrica (validità sintattica, correttezza semantica, latenza, RAM e SCI) ed eguaglia/supera la baseline cloud.
* **Inefficacia del self-repair locale (0/8 riparazioni):** a differenza dei modelli cloud (60% di recupero), insistere per 3 retry sullo stesso SLM non risolve le allucinazioni sintattiche e moltiplica latenza e CO$_2$ fino a $2.10\times$. In produzione conviene una strategia di **cascading routing** (`3b` $\rightarrow$ escalation a `7b` su errore `opa check`).
* **Impatto della semantica sullo SCI:** includendo la correttezza semantica, `qwen2.5-coder:7b` raddoppia l'accuratezza rispetto al `3b` (`90.0%` vs `46.7%`) a fronte di un costo carbonico effettivo quasi identico (`0.415` vs `0.393` $\text{gCO}_2\text{eq}$ per policy corretta).
* **Qualità operativa in container:** il profilo RAM evidenzia sia l'overlap temporaneo dovuto al timer `keep_alive` di Ollama allo switch tra modelli, sia un drift progressivo della memoria (+1.4 GB / +5.8 GB su 30 richieste), rendendo necessarie policy di eviction e riciclo dei worker in scenari di auditing continuo.

---

## Riferimento Originale
* C. Önal, M. Tonnarelli, D. A. Tamburri, I. Kumara, W.-J. van den Heuvel, *"Leveraging Architectural Context in LLM-based Access Control Policy Generation for Microservices"*, IEEE International Conference on Software Services Engineering (SSE), 2026.