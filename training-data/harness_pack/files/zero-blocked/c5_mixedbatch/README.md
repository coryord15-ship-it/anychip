# Build C5 — mixed-precision batch in the miniature engine (frees #1604)

**Zero-blocked build, Jan 1, 2027.** #1604 asks whether BF16 requests
suffer when FP8 requests share a continuous-batching engine; no engine on
the box ran a mixed-precision batch. `mixed_engine.py` extends the
session-9 miniature engine: request slots carry precision tags, each
decode step groups live slots by precision and runs each group through
its own lane (BF16 weights / FP8 weights via native `_scaled_mm`), and
per-slot step latency is recorded — so BF16 latency with FP8 neighbours
is measured against the BF16-only batch in the same engine and step loop.
Smoke: c4_vehicles/smoke_vehicles_pc.py.
