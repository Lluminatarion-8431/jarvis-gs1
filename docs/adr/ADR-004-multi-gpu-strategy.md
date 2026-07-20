# ADR-004 — Multi-GPU Strategy

**Status:** Accepted  
**Date:** 2026-07-19  
**Deciders:** Albert Rubio  
**Related:** Jarvis-GS1 Blueprint Rev 2

### Context
The platform has two independent RTX 3090s (48GB total VRAM). Two primary strategies exist:

1. **Model-per-GPU assignment** (default) — One model fully resident on GPU0, another on GPU1.
2. **Tensor / layer parallel** — Split a single large model across both GPUs.

The original single-GPU design forced constant swapping. Dual cards remove that constraint but introduce a new architectural choice with lasting operational consequences.

### Decision
**Default strategy = Model-per-GPU assignment.**

- GPU0 is the permanent home for the core supervisor model + STT.
- GPU1 is the specialist bay (Coder is the default warm occupant).
- Tensor/layer parallel is reserved exclusively for explicit “big mode” (70B+ dense or 100B-class MoE).

### Rationale
- Preserves two independent warm lanes. This is the actual value of the second 3090 for daily multi-agent work.
- Routing and voice remain swap-immune.
- Operational simplicity is higher. Debugging, power limiting, and failure isolation are cleaner.
- Tensor parallel across PCIe (no NVLink) has measurable overhead and complexity that is only justified when a single model genuinely cannot fit on one card.

### Consequences

**Positive**
- Two models can be hot simultaneously with near-zero switch cost for the supervisor.
- Voice and routing never stall during specialist swaps.
- Clear mental model for agents and for future operators.

**Negative / Accepted Trade-offs**
- Mid-size models do not get the modest speed-up that tensor parallel could provide.
- Entering big mode requires an explicit, deliberate action (and a 10–20s cost).

### Alternatives Considered
| Option | Rejected because |
|--------|------------------|
| Default tensor parallel for all mid-size models | Sacrifices the two-warm-lane advantage that justified the second 3090 |
| Dynamic switching between assignment and TP | Adds significant operational complexity for marginal gain |
| Always keep both cards in big-mode readiness | Wasteful of VRAM and power for normal daily use |
