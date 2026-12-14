# Active Learning Exercises (`PRIMM` + Faded Worked Examples)

These exercises turn passive concepts in `learn/` into **Predict → Run → Investigate → Modify → Verify** practice.

## How to Complete an Exercise

1. **Predict:** Read the header questions before running anything.
2. **Run (Productive Failure opener):** Run the file directly to observe the failure mode before implementing the fix:
   ```bash
   uv run python learn/exercises/ex01_hybrid_search_rrf_mmr.py
   ```
3. **Investigate & Modify:** Open the file, follow the **Subgoal** comments, and replace `raise NotImplementedError("TODO...")` in each exercise function.
4. **Verify:** Run `--check` to execute the automated deliberate-practice assertions:
   ```bash
   uv run python learn/exercises/ex01_hybrid_search_rrf_mmr.py --check
   ```
5. **Check Reference (only after attempting!):** Compare your design with `learn/exercises/solutions.py`.

## Exercise Sequence

| File | Subgoals Practiced | Connected Tutorials |
|---|---|---|
| `ex01_hybrid_search_rrf_mmr.py` | RRF fusion, MMR diversity, abstention gate | `05_vectors.py`, `32_hybrid_search_bm25_rerank.py` |
| `ex02_resiliency_and_budgets.py` | Backoff+jitter, circuit breaker transitions, history trimming | `18_token_budget.py`, `20_resiliency.py` |
| `ex03_intent_and_kg_routing.py` | Intent routing, 2-hop KG traversal on real `documents.json` | `31_intent_classification.py`, `ontology/02`–`03` |
| `ex04_rag_evals_and_transfer.py` | Precision@K, Recall@K, MRR, nDCG@K, `src/` contract check | `15_evals.py`, `25_rag_evals_and_optimization.py`, `ontology/04` |
| `ex05_prompts_and_structured_output.py` | Grounded prompt templates, Pydantic structured output, citation validation | `02_prompts.py`, `06_structured_output.py`, `naiverag/practical/lab07_generation.py` |
| `ex06_langgraph_and_tools.py` | Allowlisted tool dispatch, Send parallel fan-out, step ceiling | `08_agent_tools.py`, `09_langgraph.py`, `distributed_agents/` |
| `ex07_memory_and_zero_trust.py` | Canonical HMAC signing, injection + RBAC gates, tenant-scoped memory | `17_security.py`, `memory_system/`, `zero_trust_security/` |
| `ex08_production_routing_observability.py` | Conditional tier selection, RPM + USD virtual-key gate, p95 spans | `19_multi_llm.py`, `22_observability.py`, `23_conditional_llm_routing.py`, `24_virtual_keys.py` |
