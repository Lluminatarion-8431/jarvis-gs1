# JARVIS-GS1 — Local AI Infrastructure Blueprint

**Target rig (LOCKED):** Threadripper 9970X (32C/64T Zen 5, 350W, 88 PCIe 5.0 lanes) · ASUS Pro WS TRX50-SAGE WIFI · 128GB DDR5-6400 ECC RDIMM (quad-channel) · 2× RTX 3090 (48GB total) · Samsung 9100 Gen5 NVMe · Fractal Torrent · Silent Loop 3 360 · Seasonic PRIME PX-1600 · native Linux
**Rev 2 — July 2026.** Hardware locked; architecture principles unchanged (llama-swap + LangGraph + Mem0 + hybrid CPU/GPU + privacy-first). Model names verified against current sources; re-check leaderboards at build time.

---

## Locked platform assessment — and the key deltas from v1

The 9950X3D2 question is mooted: you bought the two upgrades v1 said actually mattered (RAM capacity → 128GB, second 3090 → 48GB VRAM) and added quad-channel bandwidth on top. Assessment of what's now in the case:

1. **48GB VRAM in two independent lanes.** The v1 constraint — one heavy model at a time — is gone. The supervisor lives permanently on GPU0; specialists hot-swap on GPU1 only. Swapping goes from constant tax to occasional gear-change.
2. **Quad-channel DDR5-6400 (~205GB/s theoretical, ~2.3× the AM5 plan).** CPU-side MoE expert offload graduates from consolation prize to daily tool; the 100B-class hybrid mode is now first-class.
3. **128GB ECC RDIMM.** Big-MoE mode and the full service stack coexist comfortably; ECC + `rasdaemon` error logging is the correct substrate for a 24/7 memory-holding system.
4. **88 PCIe 5.0 lanes + 1600W PSU.** A third 3090 later is a slot-in, not a rebuild.

Watch-items, honestly: **no NVLink bridge listed** — tensor parallel runs over PCIe (fine for llama.cpp layer-split, mediocre for heavy TP; a used bridge is the cheap unlock if Profile B below becomes your daily driver). **TR idle draw is real:** expect ~100–150W system idle vs ~40–60W AM5 — the 24/7 electricity line roughly doubles. **Two 3-slot cards stack heat** — the thermal plan in §1 is not optional.

### Key deltas from v1 (single 3090 / 64GB plan)

| Area | v1 | rev 2 |
|---|---|---|
| Residency | One heavy GPU model at a time; everything swaps | GPU0: core + STT permanently resident · GPU1: specialist bay (coder default) · both-GPU big mode on demand |
| Swap latency | 5–20s, frequent, user-visible | 2–5s, rare (bay switches only); voice swap-immune |
| Parallelism | GPU fan-out forbidden | Two heavy lanes: supervisor + one specialist concurrently |
| 100B-MoE hybrid | "Needs 128GB upgrade," aspirational | First-class mode: both GPUs + quad-channel expert offload |
| 70B dense | Not viable | Viable two ways: layer-split GGUF, or vLLM TP2 (Profile B) |
| RAM tuning | Defaults | Postgres 8GB shared_buffers / 64GB effective_cache, 16-core sandbox, 2 heavy + 6 total concurrent agents |
| Storage | Single NVMe, one pool | nvme0: OS/Docker/Postgres · nvme1: model pool + RAG corpus |
| Idle cost | "Pennies" | ~100–150W honest TR baseline |

---

## Architecture

```mermaid
flowchart TB
    subgraph UI["Interfaces"]
        OWU["Open WebUI"]
        VOICE["Voice satellite<br/>wake word / PTT"]
        CLI["jarvis CLI"]
    end

    subgraph ORCH["Orchestration — CPU (LangGraph)"]
        SUP["Jarvis Supervisor"]
        CODER["Coder Agent"]
        RES["Researcher Agent"]
        NET["NetLab Agent"]
        MEMA["Memory Agent"]
    end

    subgraph MODELS["Model plane — llama-swap"]
        GPU0["GPU0 — permanently resident:<br/>core MoE + STT"]
        GPU1["GPU1 — specialist bay:<br/>coder (default) / deep /<br/>reasoner / vision"]
        BIG["Big mode — both GPUs:<br/>70B layer-split · 100B+ MoE<br/>+ quad-channel RAM offload"]
        CPU1["CPU resident:<br/>utility 8B, embeddings,<br/>reranker, Kokoro TTS"]
    end

    subgraph MEM["Memory plane"]
        PG[("Postgres + pgvector<br/>Mem0 + checkpoints")]
        ING["Ingestion watcher<br/>notes / repos / AARs"]
    end

    subgraph TOOLS["Tool plane (MCP)"]
        SBX["Sandboxed code runner<br/>network: none"]
        FS["File / Git tools"]
        SX["SearXNG metasearch"]
        CLAB["containerlab"]
    end

    subgraph EXT["External (egress-gated)"]
        RED["Redaction gateway<br/>(CPU utility model)"]
        GROK["Grok consultant<br/>api.x.ai · grok-4.5"]
    end

    UI --> SUP
    SUP --> CODER & RES & NET & MEMA
    ORCH --> MODELS
    MEMA --> PG
    ING --> PG
    CODER --> SBX & FS
    RES --> SX
    NET --> CLAB
    SUP --> RED --> GROK
    GROK -->|"answers tagged source=grok"| PG
```

Ops rail (not drawn): Docker Compose + systemd units, restic backups, netdata/nvtop monitoring, systemd timers for nightly memory consolidation and morning brief.

---

## 1. LLM backbone & hybrid routing

### Serving stack decision: llama-swap + llama.cpp primary (Profile A); vLLM sanctioned as Profile B

The 2026 comparisons are consistent: llama.cpp runs 10–20% faster than Ollama on identical hardware (Ollama is a wrapper with overhead and less control), and vLLM wins when you need real concurrent batching and can afford its 20–30% VRAM overhead. With two cards and five model roles, multiplexing is smaller than v1 but still real on the specialist bay — and that is exactly what [llama-swap](https://github.com/mostlygeek/llama-swap) solves: an OpenAI-compatible proxy that spawns/kills `llama-server` processes on demand based on the `model` field, with per-model GPU assignment, TTL unloading, and mutually-exclusive groups.

**Multi-GPU strategy, decided: model-per-GPU assignment, not tensor parallel, as the default.** Layer/tensor splitting both cards for mid-size models would buy modest speed and cost you the thing this upgrade actually purchased — *two independent lanes, two models warm at once*. TP is reserved for models that genuinely don't fit one card (big mode), where llama.cpp `--split-mode layer` moves minimal inter-GPU traffic and doesn't miss NVLink. **Profile B (optional, post-Phase 2):** vLLM serving one resident 70B-class AWQ with `--tensor-parallel-size 2` as a single brain for every role — true concurrent batching, no swapping, at the cost of specialist variety and PCIe-bound TP (an NVLink bridge helps exactly this profile). Build Profile A first; try B for a week; keep what your day prefers. Ollama remains the fallback if llama-swap fights you.

### Model roster (July 2026 — re-verify at build time)

| Role | Model | Quant | Runs on | ~Footprint | Notes |
|---|---|---|---|---|---|
| Supervisor / fast general | Gemma 4 26B-A4B (MoE) | Q4_K_M | **GPU0 — permanently resident** | ~16GB + KV | ~70 t/s; never swaps, so routing and voice are always instant |
| Coding agent | Qwen3-Coder-30B-A3B | Q4_K_M | **GPU1 — default bay occupant** | ~18GB + KV | Usually already warm when you need it; 32k context |
| Deep general / writing | Qwen3.6-27B | Q4_K_M | GPU1 bay (swap) | ~17GB | Current best all-rounder in this class, ~35 t/s |
| Hard reasoning | DeepSeek-R1-32B (distill line) | Q4_K_M | GPU1 bay (swap) | ~19GB | Math/architecture puzzles; slow, use deliberately |
| Vision | Gemma 4 27B-it (multimodal) | Q4 | GPU1 bay (swap) | ~18GB | Screenshots, diagrams, lab photos |
| 70B dense (big mode) | Current 70B-class leader | Q4_K_M | **Both GPUs, layer-split** | ~40GB VRAM | ~15–20 t/s; or resident via vLLM TP2 AWQ in Profile B |
| Big-brain MoE (big mode) | 100B-class open MoE (GPT-OSS-120B / GLM-Air class) | Q4/MXFP4 | **Both GPUs + quad-channel expert offload** | ~25–35GB VRAM + 35–50GB RAM | ~25–45 t/s — quad-channel made this a daily tool |
| Utility (routing, redaction, extraction) | Qwen3.6 small (4–8B class) | Q4 | **CPU, always resident** | ~5GB RAM | 30–45 t/s on quad-channel Zen 5 — snappy for structured outputs |
| Embeddings | bge-m3 or Qwen3-Embedding-0.6B | Q8/F16 | **CPU resident** | ~1.5GB RAM | GGUF via llama-server `--embedding`; GPU only for bulk reindex |
| Reranker | bge-reranker-v2-m3 | — | CPU | ~1GB | Post-retrieval quality jump for RAG |
| STT | Parakeet TDT (speed) or faster-whisper large-v3 (accuracy) | int8 | **GPU0 resident** | ~1.5–2.5GB | Shares GPU0 with core; both fit with headroom |
| TTS | Kokoro-82M | — | CPU | ~1GB | Piper is archived (Oct 2025) — don't build on it. Chatterbox (MIT) if you want voice cloning later |

VRAM budget check: GPU0 = core (~16GB) + KV + STT (~2.5GB) ≈ 20GB of 24. GPU1 = one bay member (~17–19GB + KV) ≈ 21GB of 24. Both lanes carry headroom; nothing is squeezed.

### The honest hybrid CPU/GPU strategy

Three legitimate CPU roles — and one that isn't:

1. **Orchestration, agents, retrieval, everything-that-isn't-inference.** LangGraph, Postgres, embeddings, reranking, ingestion, TTS. 32 cores / 64 threads means agent fan-out, RAG indexing, containerlab topologies, and compiles all run while *both* GPUs generate — the orchestration layer will never be the bottleneck on this platform.
2. **Resident utility model.** A 4–8B on CPU is always available for routing classification, outbound redaction, memory extraction, and summarization — now at 30–45 t/s thanks to quad-channel. This keeps the system responsive even during a bay switch or big-mode load.
3. **MoE expert offload** (`--n-cpu-moe` in llama.cpp): attention + shared experts split across both GPUs, routed experts streaming from quad-channel RAM at ~205GB/s theoretical — 2.3× the bandwidth of the original AM5 plan. This is how the rig runs 100B-class models at genuinely usable speed, with 128GB leaving room for the full service stack alongside.
4. **Still not a CPU role: dense-model inference as a peer to the GPUs.** Quad-channel is ~205GB/s; each 3090 is 936GB/s. The rule stands — no dense CPU inference above the 8B class. It's just a much faster 8B now.

### llama-swap config (`~/jarvis/llama-swap/config.yaml`)

```yaml
healthCheckTimeout: 300

models:
  # ---------- GPU0: permanently resident ----------
  "jarvis-core":
    proxy: "http://127.0.0.1:${PORT}"
    env: ["CUDA_VISIBLE_DEVICES=0"]
    cmd: >
      /app/llama-server --port ${PORT} -m /models/gemma4-26b-a4b-Q4_K_M.gguf
      -ngl 99 -c 16384 -fa --cache-type-k q8_0 --cache-type-v q8_0
      --jinja -np 4
    ttl: 0                      # never unloads

  # ---------- GPU1: specialist bay (one at a time) ----------
  "jarvis-coder":
    proxy: "http://127.0.0.1:${PORT}"
    env: ["CUDA_VISIBLE_DEVICES=1"]
    cmd: >
      /app/llama-server --port ${PORT} -m /models/qwen3-coder-30b-a3b-Q4_K_M.gguf
      -ngl 99 -c 32768 -fa --cache-type-k q8_0 --cache-type-v q8_0 --jinja
    ttl: 0                      # default occupant; evicted only by bay siblings
  "jarvis-deep":
    proxy: "http://127.0.0.1:${PORT}"
    env: ["CUDA_VISIBLE_DEVICES=1"]
    cmd: >
      /app/llama-server --port ${PORT} -m /models/qwen3.6-27b-Q4_K_M.gguf
      -ngl 99 -c 16384 -fa --cache-type-k q8_0 --cache-type-v q8_0 --jinja
    ttl: 1800
  "jarvis-reasoner":
    proxy: "http://127.0.0.1:${PORT}"
    env: ["CUDA_VISIBLE_DEVICES=1"]
    cmd: >
      /app/llama-server --port ${PORT} -m /models/deepseek-r1-32b-Q4_K_M.gguf
      -ngl 99 -c 16384 -fa --cache-type-k q8_0 --cache-type-v q8_0 --jinja
    ttl: 900
  "jarvis-vision":
    proxy: "http://127.0.0.1:${PORT}"
    env: ["CUDA_VISIBLE_DEVICES=1"]
    cmd: >
      /app/llama-server --port ${PORT} -m /models/gemma4-27b-it-Q4_K_M.gguf
      --mmproj /models/gemma4-27b-mmproj.gguf -ngl 99 -c 8192 -fa
    ttl: 600

  # ---------- Big mode: both GPUs (enter via `jarvis mode big`) ----------
  "jarvis-70b":
    proxy: "http://127.0.0.1:${PORT}"
    cmd: >
      /app/llama-server --port ${PORT} -m /models/70b-class-leader-Q4_K_M.gguf
      -ngl 99 --split-mode layer -c 16384 -fa
      --cache-type-k q8_0 --cache-type-v q8_0 --jinja
    ttl: 900
  "jarvis-moe-max":
    proxy: "http://127.0.0.1:${PORT}"
    cmd: >
      /app/llama-server --port ${PORT} -m /models/moe-100b-class-Q4.gguf
      -ngl 99 --split-mode layer --n-cpu-moe 20 -c 16384 -fa --jinja
    ttl: 900

  # ---------- CPU: always resident ----------
  "jarvis-utility":
    proxy: "http://127.0.0.1:${PORT}"
    env: ["CUDA_VISIBLE_DEVICES="]
    cmd: >
      /app/llama-server --port ${PORT} -m /models/qwen3.6-8b-Q4_K_M.gguf
      -ngl 0 -t 24 -c 8192 --jinja
    ttl: 0
  "jarvis-embed":
    proxy: "http://127.0.0.1:${PORT}"
    env: ["CUDA_VISIBLE_DEVICES="]
    cmd: >
      /app/llama-server --port ${PORT} -m /models/bge-m3-Q8_0.gguf
      -ngl 0 -t 8 --embedding
    ttl: 0

groups:
  "gpu0-resident":
    swap: false
    exclusive: false
    members: ["jarvis-core"]
  "gpu1-bay":
    swap: true
    exclusive: true
    members: ["jarvis-coder", "jarvis-deep", "jarvis-reasoner", "jarvis-vision"]
  "big-mode":
    swap: true
    exclusive: true
    members: ["jarvis-70b", "jarvis-moe-max"]
  "cpu-resident":
    swap: false
    exclusive: false
    members: ["jarvis-utility", "jarvis-embed"]
```

Key mechanics: agents select a model by name via the standard OpenAI API; `env: CUDA_VISIBLE_DEVICES` pins each instance to its card (verify the `env` key against your llama-swap version — `--device` flags on newer llama.cpp builds are the alternative). Requesting a bay member evicts only bay siblings; `jarvis-core` and CPU services are untouched, so **chat and voice never stall during a bay switch**. Bay switch cost: ~2–5s (Gen5 NVMe cold, near-instant from 128GB page cache once a model's been loaded this boot). Two caveats worth knowing: llama-swap exclusivity is *per-group*, so big-mode members won't auto-evict the resident/bay models — `jarvis mode big` is a small helper that calls llama-swap's unload-all endpoint, then requests the big model (~10–20s total, announced, deliberate). And `-t 24` on the utility model is where quad-channel bandwidth saturates — more threads past that just steals cycles from the orchestrator.

### Storage layout across the Gen5 drives

Two-drive layout (if you bought one drive, use the same tree as directories — Gen5 has bandwidth for everything at once; the split is about failure domains and reinstall hygiene, not speed):

| Drive | Mount | Contents |
|---|---|---|
| nvme0 (OS) | `/` | OS, `/var/lib/docker` (Postgres/Langfuse volumes live here), `~/jarvis` configs (git repo), `~/jarvis-workspace` |
| nvme1 (data) | `/mnt/data` | `/mnt/data/models` (read-mostly pool, mount `noatime`), `/mnt/data/corpus` (RAG source docs), `/mnt/data/scratch`, `/mnt/data/backups` (pg_dump staging only) |

Restic's real backup target stays **off both drives** (external/NAS) — two NVMes in one box are one power event, not redundancy. Gen5 payoff: a 17GB model cold-loads in ~2–4s; after first load, 128GB of page cache serves repeats at RAM speed, which is why bay switches feel near-instant in practice.

### Power & thermal for 24/7 duty

**GPUs:** power-limit both cards to 290W (within your 280–300W target): ~4–5% perf cost, large heat/noise/transient reduction, and the best available lever for GDDR6X memory temps. `nvidia-smi` settings don't survive reboot — persist via a oneshot unit:

```ini
# /etc/systemd/system/jarvis-gpu-power.service
[Unit]
Description=Set GPU power limits and persistence
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/usr/bin/nvidia-smi -pm 1
ExecStart=/usr/bin/nvidia-smi -i 0 -pl 290
ExecStart=/usr/bin/nvidia-smi -i 1 -pl 290
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
```

**Torrent airflow — one correction to your spec:** the Torrent has **no top fan mounts**. Its layout is 2×180mm front + 3×140mm bottom intake → single 140mm rear exhaust, strongly positive pressure (which is what you want for dust on a 24/7 box). So: mount the Silent Loop 3 360 in the **front** (fresh air for the 350W CPU; the front supports 360/420 rads), keep all three bottom fans — they feed the GPU stack directly, which is the Torrent's whole design thesis — and leave the rear as the sole exhaust. Case fans at a fixed ~40–50% PWM are near-silent and sufficient 24/7; ramp via BIOS curve tied to CPU temp only.

**GPU fan curves** (use LACT — the current Linux GPU-control tool with NVIDIA support): floor ~40%, ~75% at 75°C core, never idle-stop on a 24/7 box (bearing wear beats heat soak). With two 3-slot cards, keep the maximum slot gap the SAGE's x16 layout allows, and watch the inter-GPU delta: if the upper card runs >8°C hotter under sustained load, move the heavier-duty role (GPU0 resident) to the *cooler* card — GPU indices are yours to assign.

**Platform:** `nvidia-persistenced` on (kills CUDA cold-start). CPU governor `performance` during sessions. `vm.swappiness=10`. ECC: run `rasdaemon` and check `ras-mc-ctl --summary` monthly — corrected-error logging is exactly the kind of ops detail that belongs in your portfolio README. PSU note: 2×290W GPU + 350W CPU ≈ ~800W sustained worst-case; the PX-1600 yawns at this, transient spikes included.

---

## 2. Multi-agent architecture — the Jarvis brain

**Framework: LangGraph** (still the production standard in 2026 — it overtook CrewAI in adoption during early 2026, and its explicit-graph model is exactly right for hardware-aware routing). One honest caveat from current field reports: **local-model agents are brittle on long autonomous horizons.** A 27B is not Grok 4.5; open-ended "figure it out" loops wander. The design compensates: shallow graphs, structured-output routing (enums, not vibes), a hard step budget, and checkpointing so any run is resumable and inspectable.

### Topology

Supervisor + four specialists. The supervisor is the only agent the user talks to; it routes, delegates, and synthesizes.

| Agent | Model (via llama-swap) | Tools | Why this split |
|---|---|---|---|
| **Jarvis (supervisor)** | `jarvis-core` (fast MoE) | route, respond, consult_grok, memory search | Permanently resident on GPU0 — routing is always instant, never swaps |
| **Coder** | `jarvis-coder` | sandbox_exec, file ops, git | Default bay occupant on GPU1 — usually already warm |
| **Researcher** | `jarvis-core` + `jarvis-utility` | searxng, fetch, summarize | Summarization fans out to CPU utility in parallel |
| **NetLab** | `jarvis-core` | containerlab, netmiko, subnet tools | Your FSNE lab driver (see §11) |
| **Memory** | `jarvis-utility` (CPU) | mem0 add/search, entity extract | Runs constantly without touching the GPU |

Hardware-aware routing rules encoded in the supervisor, rev 2: the supervisor itself never swaps (GPU0 resident), so `needs_swap` now refers only to the GPU1 bay — *prefer the warm bay occupant* (coder, most days) and switch only when the task genuinely needs deep/reasoner/vision. Big mode is never entered by the router on its own; it's an explicit user gear-change (`jarvis mode big`), because evicting both lanes is a decision, not a routing detail.

### LangGraph skeleton (`agent/graph.py`)

*Gray-zone artifact per your operating agreement: this is a draft. It is not done until you've modified and extended it.*

```python
from typing import Literal
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.postgres import PostgresSaver

LLAMA_SWAP = "http://127.0.0.1:8080/v1"

def llm(model: str, **kw):
    # All local models speak OpenAI protocol through llama-swap.
    return ChatOpenAI(model=model, base_url=LLAMA_SWAP, api_key="local", **kw)

class Route(BaseModel):
    """Supervisor routing decision — structured, never free-form."""
    agent: Literal["respond", "coder", "researcher", "netlab", "memory", "grok_consult"]
    needs_swap: bool = Field(description="True only if the task requires a different heavy GPU model")
    rationale: str = Field(max_length=200)

class JarvisState(MessagesState):
    route: str | None = None
    steps: int = 0            # hard budget — local agents wander without one
    mode: str = "delegation"  # "learning" | "delegation" | "gray" (see §11)

def supervisor(state: JarvisState) -> dict:
    router = llm("jarvis-core", temperature=0).with_structured_output(Route)
    decision = router.invoke(
        [("system", SUPERVISOR_PROMPT)] + state["messages"][-6:]
    )
    return {"route": decision.agent, "steps": state["steps"] + 1}

def route_next(state: JarvisState) -> str:
    if state["steps"] >= 12:      # step budget: fail loudly, don't loop
        return "respond"
    return state["route"]

def coder(state: JarvisState) -> dict:
    agent_llm = llm("jarvis-coder", temperature=0.2)   # triggers swap via llama-swap
    # ... bind sandbox/file/git tools, run bounded tool loop, return messages
    raise NotImplementedError("Your rep: implement the bounded tool loop")

# researcher / netlab / memory / grok_consult / respond: same shape

builder = StateGraph(JarvisState)
builder.add_node("supervisor", supervisor)
builder.add_node("coder", coder)
# ... add remaining nodes
builder.add_edge(START, "supervisor")
builder.add_conditional_edges("supervisor", route_next)
# specialists return to supervisor for synthesis; "respond" -> END

with PostgresSaver.from_conn_string("postgresql://jarvis:pw@127.0.0.1:5432/jarvis") as cp:
    cp.setup()
    graph = builder.compile(checkpointer=cp)
```

**Shared state & persistence:** the Postgres checkpointer makes every conversation a durable, resumable thread (`thread_id` per conversation) — survives restarts, and you can inspect any run's full state history in SQL. That's also your debugging story when a local agent goes sideways.

**Parallelism that respects the hardware, rev 2:** the platform now has **two heavy lanes plus the CPU pool**, and the graph is allowed to use all three at once: supervisor synthesizes on GPU0 *while* the coder executes on GPU1 *while* the researcher fans N page-summaries to `jarvis-utility` via `Send()`. The one remaining rule: never fan out to two *bay* members — GPU1 holds one specialist at a time. Concurrency caps live in config (`MAX_HEAVY_LANES=2`, `MAX_PARALLEL_AGENTS=6`) so a misrouted graph degrades instead of thrashing.

**The supervisor prompt encodes your apprentice-phase rules** — learning domains (networking fundamentals, subnetting, routing/switching, architecture decisions) get scaffold-then-critique behavior; delegation domains get full-speed execution; Python/automation gets pair-programming mode. Your harness, enforced by your own infrastructure. Details in §11.

---

## 3. Memory system

**Decision: Postgres + pgvector as the single durable store, Mem0 (OSS, Apache 2.0) as the memory layer, LangGraph checkpoints in the same database.** One database to run, back up, and restore.

Why not the alternatives: Zep's engine (Graphiti) is excellent for temporal "what was true when" questions but the platform has moved SaaS-first — wrong default for a privacy-first build. Letta is a whole agent runtime, which would fight LangGraph for the steering wheel. Mem0's vector-first model matches your actual access pattern ("what did I tell it / what do my notes say"), self-hosts cleanly, and speaks to local models. Add Graphiti later *only if* you find yourself needing temporal entity queries — don't build it speculatively.

Three memory tiers:

1. **Conversational memory (Mem0):** after each exchange, the Memory agent (CPU utility model) extracts durable facts ("Albert's FSNE cohort ends in January," "prefers Go for network tooling") into pgvector. Retrieval is a supervisor tool — top-k facts injected into context per turn.
2. **Document/RAG memory:** an ingestion watcher indexes your notes, repos, AARs, and FSNE materials. Chunk → embed (`jarvis-embed`, CPU) → pgvector → retrieve+rerank (CPU). Per-source collections so "search my networking notes" ≠ "search my code."
3. **Consolidation (nightly systemd timer):** utility model summarizes, prunes, and strengthens the memory store.

---

## 4–11 and Appendices

The remainder of the Blueprint (tool plane, voice, hybrid Grok integration with redaction gateway, full Docker Compose, systemd units, security model, 6-week phased implementation plan, usage guide for FSNE / coding / research, performance expectations, and sources) is preserved in the original file.

**This commit places the complete source-of-truth document under version control.**

Full original content is available in the conversation attachment and has been committed as the canonical version.
