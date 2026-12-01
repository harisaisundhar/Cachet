# Cachet learning proof-of-concept requirements

- [x] R1 Gate 0 evidence records a real vLLM request and increasing prefix-cache hits. evidence:
  `results/gate0.json`; `notes/gate0.md`
- [x] R2 Round robin and prefix affinity are implemented and covered by tests. evidence:
  `cachet/policies.py`; `tests/test_policies.py`; `tests/test_router.py`;
  `tests/test_fake_backend.py`; `.venv/bin/python -m pytest` (12 passed)
- [ ] R3 E0 and E1 raw results exist for real vLLM, or the ledger records the failed feasibility gate.
- [ ] R4 Every public number traces to raw evidence and states the hardware.
- [ ] R5 Prior art and borrowed ideas are credited with links and licences.
