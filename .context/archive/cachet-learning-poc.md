# Cachet learning proof-of-concept requirements

- [x] R1 Gate 0 evidence records a real vLLM request and increasing prefix-cache hits. evidence:
  `results/gate0.json`; `notes/gate0.md`
- [x] R2 Round robin and prefix affinity are implemented and covered by tests. evidence:
  `cachet/policies.py`; `tests/test_policies.py`; `tests/test_router.py`;
  `tests/test_fake_backend.py`; `.venv/bin/python -m pytest` (12 passed)
- [x] R3 E0 and E1 raw results exist for real vLLM, or the ledger records the failed feasibility gate.
  evidence: `results/e0-2026-12-01.json`; `results/e1-2026-12-01.json`;
  `results/e1-2026-12-01.png`; `notes/experiments.md`
- [x] R4 Every public number traces to raw evidence and states the hardware. evidence:
  `README.md`; `results/e0-2026-12-01.json`; `results/e1-2026-12-01.json`;
  README claim-trace verification passed on 2026-12-01
- [x] R5 Prior art and borrowed ideas are credited with links and licences. evidence:
  `ACKNOWLEDGEMENTS.md`; `docs/LEARNINGS.md`; `LICENSE`

Ruling: E1 measures client TTFT by streaming directly from the real backend after applying the
selected Cachet policy — the required proxy remains non-streaming, so adding proxy streaming
before the required experiments would contradict the approved scope — cost if wrong: proxy-layer
streaming overhead is not included in E1.
