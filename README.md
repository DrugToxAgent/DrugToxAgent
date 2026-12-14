# DrugToxAgent

**DrugToxAgent** is a virtual pharmacologist for general-purpose toxicity prediction, cross-evidence conflict arbitration, and constrained molecular redesign across bioactive small molecules.

Built on a stateful LangGraph workflow, DrugToxAgent coordinates five specialized agents covering molecular structure characterization, biomedical literature and knowledge-graph retrieval, multi-provider toxicity prediction, Delphi-style evidence arbitration, and parent-referenced bioisosteric redesign. The same workflow supports pharmaceuticals, agrochemical scaffolds, and cosmetic ingredients under configurable endpoint objectives and structural constraints.

---

## Key Capabilities

- **Endpoint-Aligned Multi-Source Assessment**: Aligns structural alerts, quantitative QSAR/ML predictions, and grounded biomedical literature onto a shared canonical registry of 197 toxicity endpoints plus a fixed five-endpoint core panel (DILI, hERG, Ames mutagenicity, carcinogenicity, and respiratory toxicity).
- **Citation-Backed Structural Alert Policy**: Matches 63 curated SMARTS patterns and maps 17 high-specificity Tier-1 alerts to citation-backed `(endpoint, severity)` pairs (`structure-alert-mapping-v1.0`), avoiding false-positive conflict triggers from promiscuous motifs.
- **Grounded Literature & Knowledge-Graph Fusion**: Retrieves and deduplicates evidence from PubMed, Europe PMC (including open-access full-text XML sections), PubChem, ChEMBL, DrugCentral, and local OptimusKG (DuckDB/Parquet), verifies verbatim excerpts, and computes a bounded virtual-tool vote (`literature-fusion-v1.2`) with tool-consensus dilution protection.
- **Evidence Debate Arbitration**: Detects formal cross-source contradictions and convenes a multi-round Delphi debate among domain-isolated Structure, Toxicity, and Literature Advocates before an LLM Judge, scoring a 3D Argument Strength Matrix (quality, specificity, convergence) and selecting quantitative fusion estimators.
- **Separated Verdict, Risk & Confidence Channels**: Reports dual-track clinical (`clinical_verdict`) and environmental (`ecotox_verdict`) verdicts alongside an independent quantitative `overall_risk_index` and epistemic `confidence`.
- **Parent-Referenced Molecular Redesign**: The **Bioisostere Agent** couples ADMETopt candidate discovery (or SHA-256-verified import) with protected-scaffold retention gates, isolated structure-only baseline/candidate re-evaluation under frozen predictor rosters, optional aqueous-solubility utility weighting (admetSAR 2.0 with run-wide RDKit/ESOL fallback), Hybrid Pareto Top-K portfolio selection, and post-optimization docking comparison (AutoDock Vina / SwissDock).
- **End-to-End Provenance**: Every stage records policy/configuration/contract hashes, raw provider responses, and timestamped entries on a file-backed provenance blackboard (`data/blackboard/*.json`).

---

## Architecture

### Agent Core and Specialized Agents

**DrugToxAgent Core** (`agents/graph.py`, `agents/state.py`, `main.py`) manages input resolution, graph routing, deterministic fan-in synchronization, a decoupled human-in-the-loop (HITL) review checkpoint, and unified report generation across five specialized agents:

1. **Structure Agent** (`agents/structure_agent.py`, `tools/structure_tools.py`): Validates valence, computes 12 RDKit 2D physicochemical descriptors, annotates SMARTS structural alerts, generates ETKDGv3/MMFF94 3D conformer ensembles, queries the optional SIMG\* stereoelectronic worker, and runs Meeko / AutoDock Vina / SwissDock receptor-ligand docking.
2. **Literature Agent** (`agents/literature_agent.py`, `tools/literature_tools.py`, `tools/literature_fusion.py`): Executes endpoint-expanded retrieval across PubMed, Europe PMC, PubChem, ChEMBL, DrugCentral, and local OptimusKG, performs target-grounded mechanistic and quantitative LLM extraction, and fuses literature evidence with predictive scores.
3. **Toxicity Prediction Agent** (`agents/toxicity_agent.py`, `tools/toxicity_tools.py`, `utils/toxicity_summary.py`): Queries ADMETlab 3.0, DeepToxLab, ProTox-3.0, and toxCSM with retries, caching, quota management, circuit breakers, composite subendpoint resolution, and conservative LLM outlier screening. Named-parent assessments also query official FDA DILIrank 2.0, FDA LTKB (DILIst), and NIH LiverTox (NCBI Bookshelf OAI-PMH XML) as separate regulatory/clinical reference context that never enters numerical predictor averages.
4. **Swarm Consensus Agent** (`agents/consensus_agent.py`): Normalizes upstream risk tiers, runs multi-round Delphi debate arbitration on conflicting endpoints (with deterministic weighted-vote and heuristic fallbacks when LLM calls fail or are disabled), fuses endpoint scores, and computes final clinical/ecotoxicological verdicts and confidence.
5. **Bioisostere Agent** (`agents/graph.py`, `tools/admetopt_client.py`, `utils/admetopt_preselection.py`, `utils/hybrid_pareto_ranker.py`, `tools/solubility_tools.py`): Discovers or imports candidate modifications via ADMETopt, enforces Bemis-Murcko / explicit protected-scaffold retention (`R_scaf`), ECFP4 similarity, QED, and SA preselection gates, re-evaluates the parent baseline and Top-K cohort in structure-only mode under identical predictor rosters, optionally incorporates aqueous solubility (`logS` and `ΔlogS`), and selects a diversity-constrained Top-K portfolio.

### Workflow Execution and Provenance Blackboard

Runtime data flows between nodes through the typed in-memory `DrugToxState` (`agents/state.py`), while each agent concurrently persists structured audit payloads to a thread-safe, file-backed **Provenance Blackboard** (`utils/blackboard.py` under `data/blackboard/`):

```text
  Input (SMILES / Drug Name / Natural Language / CSV Batch)
                           │
             ┌─────────────┴─────────────┐
             ▼                           ▼
     Structure Agent              Literature Agent
             │                           │
    valid descriptors?                   │
       ├── yes ──► Toxicity Prediction   │
       │                 Agent           │
       └── no (fallback)   │             │
             │             ▼             ▼
             └──────► Swarm Consensus Agent ◄─┘  (deterministic fan-in barrier)
                           │
                           ▼
                    Consensus Review (lightweight HITL interrupt checkpoint)
                           │
         ┌─────────────────┴──────────────────┐
         │ toxic / requires_modification      │ non-toxic / other (or detox disabled)
         ▼                                    │
  Bioisostere Agent                           │
  (ADMETopt -> structure-only baseline &      │
   cohort re-eval -> optional solubility ->   │
   Hybrid Pareto Top-K portfolio)             │
         │                                    │
         └─────────────────┬──────────────────┘
                           ▼
                  Finalize Run Audit ──► JSON / Web / PDF Report + Blackboard Snapshot
```

**Blackboard Topics (`data/blackboard/`)**:

| Topic File | Constant | Writer / Consumer | Stored Provenance |
| --- | --- | --- | --- |
| `structure.json` | `TOPIC_STRUCTURE` | Written by **Structure Agent** | Descriptors, SMARTS alerts & policy identity, conformers, docking scores, SIMG\* payload |
| `literature.json` | `TOPIC_LITERATURE` | Written by **Literature Agent** | Target compound, retrieved paper count, grounded evidence count |
| `toxicity.json` | `TOPIC_TOXICITY` | Written by **Toxicity Prediction Agent** | Normalized endpoint predictions, fixed-panel summary, outlier screening, FDA/NIH reference records |
| `debates.json` | `TOPIC_DEBATES` | Written by **Swarm Consensus Agent**; queried by Web UI (`query(TOPIC_DEBATES, run_id)`) | Multi-round Advocate arguments, Judge sufficiency checks, clarifications, and rulings |
| `consensus.json` | `TOPIC_CONSENSUS` | Written by **Swarm Consensus Agent** | Clinical/ecotox verdicts, risk index, confidence, and consensus-adjusted endpoint scores |
| `bioisostere.json` | `TOPIC_BIOISOSTERE` | Written by **Bioisostere Agent** | Optimization/contract/policy hashes, ADMETopt job metadata, ranked candidates, diagnostics, and solubility audit |

*(A legacy `rescue.json` topic is retained in read-only mode so archived historical replay artifacts remain inspectable in the Web UI.)*

At the end of a CLI run, `blackboard.snapshot(run_id)` exports a consolidated JSON snapshot across all blackboard topics for reproducible archival.

---

## Repository Structure

```text
DrugToxAgent/
├── agents/                      # LangGraph state, core router, and specialized agents
│   ├── state.py                 # Typed DrugToxState schema, reducers, and deterministic hashes
│   ├── graph.py                 # Core workflow routing, HITL review, and Bioisostere Agent pipeline
│   ├── structure_agent.py       # 2D/3D descriptors, SMARTS alerts, SIMG*, and docking
│   ├── literature_agent.py      # Biomedical literature & knowledge-graph retrieval and extraction
│   ├── toxicity_agent.py        # Multi-tool toxicity prediction, outlier screening, and reference lookup
│   ├── consensus_agent.py       # Conflict detection, Delphi debate arbitration, and score fusion
│   └── ablation.py              # Tool-only consensus-free assessment for `--no-consensus` ablation
├── tools/                       # Tool adapters and domain policies
│   ├── structure_tools.py       # RDKit, AutoDock Vina, and SwissDock wrappers
│   ├── smarts_patterns.py       # Curated 63-pattern SMARTS toxicophore library
│   ├── structure_alert_policy.py# Tier-1 alert-to-endpoint mapping loader
│   ├── simg_client.py           # Host HTTP client and cache for the SIMG* worker
│   ├── toxicity_tools.py        # ADMETlab 3.0, DeepToxLab, ProTox-3.0, and toxCSM adapters
│   ├── toxicity_endpoint_registry.py # Canonical 197-endpoint registry and composite resolver
│   ├── hepatotoxicity_evidence.py    # Official FDA DILIrank 2.0, LTKB DILIst, and NIH LiverTox adapters
│   ├── literature_tools.py      # PubMed, Europe PMC, PubChem, ChEMBL, DrugCentral, and OptimusKG
│   ├── literature_fusion.py     # Bounded literature virtual-vote fusion module
│   ├── admetopt_client.py       # ADMETopt scaffold discovery, job polling, and artifact import
│   └── solubility_tools.py      # admetSAR 2.0 aqueous solubility client and RDKit/ESOL fallback
├── models/
│   └── llm_client.py            # OpenAI-compatible LLM client (default model: glm-4.7)
├── configs/                     # Versioned YAML configuration and SHA-256-hashed policies
│   ├── system_config.yaml       # LLM settings (`glm-4.7`) and optimization defaults
│   ├── structure_alert_policy.yaml
│   ├── literature_fusion_policy.yaml
│   ├── detox_ranking_policy.yaml
│   └── detox_ranking_policy_extended.yaml
├── utils/                       # Prompts, ranking, reporting, caching, and provenance utilities
│   ├── blackboard.py            # Thread-safe file-backed provenance blackboard
│   ├── hybrid_pareto_ranker.py  # Constrained Hybrid Pareto and weighted geometric utility ranker
│   ├── admetopt_preselection.py # Protected-scaffold retention and MaxMin cohort preselection
│   ├── toxicity_summary.py      # Fixed-panel median aggregation and paired delta comparisons
│   ├── solubility_ranking.py    # Decimal-logistic solubility desirability transforms
│   ├── endpoint_taxonomy.py     # Clinical, secondary human, and ecotoxicological endpoint weights
│   ├── calibration.py           # ECE and Brier calibration metrics
│   ├── web_report_bundle.py     # Unified Web report bundle builder
│   ├── pdf_report.py            # Publication-ready PDF toxicity report generator
│   ├── run_progress.py          # Step-level progress tracking for live runs
│   ├── tool_cache.py            # Optional disk-backed JSON cache for external tool responses
│   └── prompts.py               # Structured JSON prompt templates across agents
├── simg_worker/                 # Isolated FastAPI worker for SIMG* stereoelectronic graphs
├── third_party/simg/            # Vendored upstream SIMG model package (MIT License)
├── web/                         # FastAPI backend (`web/backend/`) and React/Vite/TS frontend (`web/frontend/`)
├── data/
│   ├── benchmarks/              # Five toxicity endpoint benchmark datasets (CSV)
│   ├── cases/                   # Baked replay cases for the Web application
│   └── blackboard/              # Persistent runtime blackboard outputs (git-ignored)
├── docs/
│   └── SIMG_RUNTIME.md          # Detailed SIMG* Windows/WSL 2 and Linux setup & runtime reference
├── scripts/                     # Operational, validation, and SIMG* worker management scripts
├── tests/                       # Unit, graph integration, SIMG* worker, and Web replay test suites
├── main.py                      # Command-line and CSV batch entry point
├── pyproject.toml               # Python package metadata and dependencies (single source of truth)
├── environment.yaml             # Conda environment specification
├── .env.example                 # Environment variable template
└── LICENSE                      # MIT License
```

---

## Getting Started

### 1. Environment Setup

`pyproject.toml` is the single source of truth for Python dependencies. You can install DrugToxAgent with Conda (recommended for RDKit) or `pip`:

```bash
# Option A: Conda + editable pip install
conda env create -f environment.yaml
conda activate drugtoxagent

# Option B: Existing Python >= 3.10 environment
pip install -e .
pip install -e ".[dev]"   # optional: test dependencies (pytest, httpx, pytest-asyncio)
```

### 2. Environment Variables

Copy `.env.example` to `.env` and configure your LLM credentials and NCBI contact email:

```bash
cp .env.example .env
```

Key variables in `.env`:
- `OPENROUTER_API_KEY`: API key for your OpenAI-compatible LLM provider.
- `OPENROUTER_BASE_URL`: OpenAI-compatible base URL (defaults to `https://openrouter.ai/api/v1`; also supports Zhipu BigModel `https://open.bigmodel.cn/api/paas/v4`).
- `OPENROUTER_MODEL`: Default LLM backbone (`glm-4.7`, matching `configs/system_config.yaml` and `models/llm_client.py`).
- `NCBI_EMAIL`: Valid contact email required by NCBI Entrez E-utilities (PubMed and NIH LiverTox Bookshelf queries).
- `TOXICITY_REFERENCE_ALLOW_NETWORK`: Set to `true` (default) to query official FDA DILIrank/LTKB and NIH LiverTox sources, or `false` for offline runs.
- `OPTIMUSKG_DATA_DIR` *(optional)*: Path to local OptimusKG Parquet files (`nodes.parquet` and `edges.parquet`) for deterministic knowledge-graph lookups.

---

## Usage

### Command-Line Interface

```bash
# Analyze by SMILES (auto-detected)
python main.py --input "CC(=O)Nc1ccc(O)cc1" --endpoints DILI,hERG,Ames

# Analyze by generic drug name (resolved via PubChem)
python main.py --input "Acetaminophen" --endpoints DILI

# Natural-language query (English or Chinese; parses endpoints and solubility/redesign switches)
python main.py --input "Assess Regorafenib hERG and DILI risk and propose safer candidates"
python main.py --input "评估阿司匹林的肝毒性与致突变风险"

# Enable the optional per-run aqueous-solubility secondary objective during Bioisostere ranking
python main.py --input "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)c(F)c2)ccn1" --endpoints hERG --solubility --output report.json

# Batch CSV evaluation (dynamically maps compound/SMILES/endpoint columns)
python main.py --batch input.csv --output batch_reports.json
```

### Target-Only Fast Path & Ablation Switches (Bulk Screening)

For large benchmark batches that evaluate specific target endpoints, enable `--target-only`. It narrows endpoint scope and skips non-contributing engineering overhead while preserving structural alerts, concurrent multi-model prediction, literature retrieval, conflict debate, and literature fusion:

```bash
# Full agentic fast path for a single benchmark endpoint
python main.py --batch input.csv --endpoints DILI --target-only --output out.json

# Ablation switches (--no-literature, --no-rag, --no-consensus)
python main.py --batch input.csv --endpoints DILI --target-only --no-literature --output out_no_lit.json
python main.py --batch input.csv --endpoints DILI --target-only --no-rag --output out_no_rag.json
python main.py --batch input.csv --endpoints DILI --target-only --no-consensus --output out_no_cons.json
```

Each report emits `target_predictions` with `prediction` (`toxic` / `non-toxic` / `unknown`), `score`, `tool_score`, `fused_score`, `literature_vote`, `fusion_strategy`, and `basis` (`fused_tools_plus_literature` / `fused_tools` / `tools_only`). Use `--no-target-only` to force the full five-endpoint pipeline when `toxicity.target_only: true` is configured in `configs/system_config.yaml`.

### Web Application

DrugToxAgent includes an interactive FastAPI + React/TypeScript web interface supporting live Server-Sent Events (`/api/runs/{id}/stream`), structural & SIMG\* explorers, endpoint evidence & multi-round debate cards, Bioisostere Agent candidate portfolios, and JSON/Markdown/PDF export:

```bash
# Install frontend dependencies once
cd web/frontend && npm install && cd ../..

# Launch both FastAPI backend and Vite dev server
python -m web.dev
```

---

## SIMG* Runtime (Optional Stereoelectronic Worker)

The **Structure Agent** automatically attempts to query a local **SIMG\*** worker at `http://127.0.0.1:8765` to produce stereoelectronic atom/lone-pair/bond graphs, three reference PNG figures (`interaction_matrix`, `atomic_charge_graph`, `element_simg_graph`), and interactive SVG matrix/graph views in the Web report.

- **Graceful fallback**: No toggle is required to run DrugToxAgent without SIMG\*. When the worker is offline or the input molecule is outside SIMG\*'s domain (such as multi-component salts or charged ions), `simg_analysis` records `unavailable` or `unsupported` and the rest of the workflow proceeds normally.
- **Quick start (Windows 11 + WSL 2 Ubuntu)**:
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\scripts\setup_simg_wsl.ps1
  powershell -ExecutionPolicy Bypass -File .\scripts\start_simg_worker.ps1 -Device auto
  powershell -ExecutionPolicy Bypass -File .\scripts\check_simg_worker.ps1
  ```
- **Quick start (Native Linux)**:
  ```bash
  bash ./scripts/setup_simg_worker.sh
  SIMG_DEVICE=auto bash ./scripts/start_simg_worker.sh
  ```

For full Windows/WSL 2 installation instructions, environment variables, checkpoint verification details, and smoke tests, see [`docs/SIMG_RUNTIME.md`](docs/SIMG_RUNTIME.md).

---

## Benchmarks and Testing

- **Endpoint Benchmark Datasets**: `data/benchmarks/` provides curated CSV benchmark sets across the five core panel endpoints (`Hepatotoxicity.csv`, `Cardiotoxicity.csv`, `Mutagenicity.csv`, `Carcinogenicity.csv`, and `Respiratory.csv`), paired with calibration utilities (ECE and Brier score) in `utils/calibration.py`.
- **Automated Test Suites**:
  ```bash
  # Core Python, workflow, policy, and Web backend tests
  pytest tests --ignore=tests/simg_worker -q

  # Frontend unit and build checks
  cd web/frontend
  npm test -- --run
  npm run build
  ```

---

## License

Released under the [MIT License](LICENSE). Vendored SIMG components under `third_party/simg/` are distributed under their upstream [MIT License](third_party/simg/LICENSE).
