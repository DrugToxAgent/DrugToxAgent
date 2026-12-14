# SIMG* Runtime Guide

DrugToxAgent integrates **SIMG\*** (stereoelectronics-infused molecular graphs) as an isolated local worker service used by the **Structure Agent** to generate atom, lone-pair (`LP`), and bond (`BND`) graphs, NBO-approximated atomic charges, and directed donor-acceptor interaction probabilities (`LP->LP`, `LP->BND`, `BND->LP`, `BND->BND`).

## Scope and Graceful Degradation

- **Non-scoring mechanistic context**: SIMG\* outputs are phase-one structural evidence and visualization artifacts only. Predicted link probabilities represent learned NBO interaction likelihoods rather than toxicity probabilities, and never alter quantitative endpoint predictions, fused consensus scores, or candidate rankings.
- **Supported chemical inputs**: Single-component, formally neutral, closed-shell organic molecules within the worker's size and element limits. Multi-component salts, formally charged species, and radicals intentionally return `unsupported` rather than silently neutralizing or altering chemical identity.
- **Fault isolation**: If the worker is not running, busy, or times out, `tools/simg_client.py` records `unavailable`, `timeout`, `unsupported`, or `error` in `structure_features.simg_analysis` and continues the RDKit, toxicity prediction, literature retrieval, consensus arbitration, and Bioisostere Agent workflows without interruption.

## Host-Worker Architecture

```text
DrugToxAgent Host (Windows 11 or Linux)
    -> http://127.0.0.1:8765
    -> Isolated Ubuntu / WSL 2 FastAPI worker (simg_worker.app)
    -> Pinned gomesgroup/simg source + pretrained LP & NBO checkpoints
```

The host client (`tools/simg_client.py`) performs a cached health check, enforces a per-request deadline, validates the JSON response contract (`simg_worker/contract.py`), and caches ready results in memory (with optional disk caching when `DRUGTOX_TOOL_CACHE_DIR` is set). The worker admits one active inference at a time and immediately returns `worker_busy` (`unavailable`) to concurrent requests instead of queueing past caller deadlines.

## Setup and Operations

### Windows 11 + WSL 2 (Ubuntu)

Prerequisites:
- Windows 11 with WSL 2 and an `Ubuntu` distribution
- Conda or Miniforge installed inside Ubuntu
- Optional NVIDIA GPU with WSL CUDA support (automatically falls back to CPU when CUDA is unavailable)

From PowerShell in the repository root:

```powershell
# 1. Provision isolated Conda environment, verify upstream commit & checkpoint SHA-256 hashes
powershell -ExecutionPolicy Bypass -File .\scripts\setup_simg_wsl.ps1

# 2. Start the persistent worker in the background and wait for /health readiness
powershell -ExecutionPolicy Bypass -File .\scripts\start_simg_worker.ps1 -Device auto

# 3. Check worker health and run real-molecule HTTP smoke verification
powershell -ExecutionPolicy Bypass -File .\scripts\check_simg_worker.ps1
powershell -ExecutionPolicy Bypass -File .\scripts\smoke_simg_worker.ps1
```

Optional per-user Windows logon startup task:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_simg_worker_task.ps1 -Device auto
```

### Native Linux / Ubuntu

```bash
bash ./scripts/setup_simg_worker.sh
SIMG_DEVICE=auto bash ./scripts/start_simg_worker.sh
```

## Upstream Provenance and Checkpoint Compatibility

- **Pinned upstream revision**: `gomesgroup/simg@8667245c122324fda44af1d4966a770b9da7d947` cloned outside the DrugToxAgent checkout (`/home/$USER/.cache/drugtoxagent-simg/upstream-8667245c1223`) so Git provenance checks always resolve against the upstream repository.
- **Startup verification**: At worker startup, `simg_worker/runtime.py` verifies the upstream Git `HEAD` commit, rejects dirty working trees, and checks the SHA-256 digests of `lp_pred_model.ckpt` and `nbo_pred_model.ckpt` (downloaded from Hugging Face `gomesgroup/simg` or copied from `SIMG_REFERENCE_DIR` if set).
- **Checkpoint loader**: `simg_worker/checkpoint_loader.py` deterministically reconciles two Lightning 1.6/1.7 -> PyG 2.7 / Lightning 2.5 state-dict format differences (regenerated PNA degree buffers and verified identical legacy GAT `lin_src`/`lin_dst` tensors) while keeping all remaining parameter keys strict.

## Configuration Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `SIMG_WORKER_URL` | `http://127.0.0.1:8765` | Local FastAPI worker URL queried by `SimgClient` |
| `SIMG_DEVICE` | `auto` | Worker execution device (`auto`, `cuda`, or `cpu`) |
| `SIMG_REQUEST_TIMEOUT` | `30` | Per-molecule inference timeout in seconds |
| `SIMG_HEALTH_TIMEOUT` | `1` | Health-check timeout in seconds |
| `SIMG_HEALTH_TTL` | `15` | Successful health-check reuse window in seconds |
| `SIMG_HEALTH_FAILURE_TTL` | `1` | Failed health-check reuse window to avoid timeout convoys |
| `SIMG_CACHE_TTL` | `3600` | In-memory ready-result TTL in seconds |
| `SIMG_CACHE_SIZE` | `128` | Maximum cached ready results in host memory |
| `SIMG_REFERENCE_DIR` | *(unset)* | Optional local directory containing `simg/checkpoints/*.ckpt` to reuse during setup |

## Worker and Frontend Verification

Inside Ubuntu / WSL:

```bash
RUN_SIMG_REAL=1 pytest tests/simg_worker/test_real_runtime.py -q
pytest tests/simg_worker tests/test_simg_client.py tests/test_simg_state_integration.py -q
```

Web frontend report rendering tests:

```bash
cd web/frontend
npm test -- --run
npm run build
```
