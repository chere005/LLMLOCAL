<!-- AgentSuite:reference:begin -->
Read and follow the shared baseline at `~/GIT/AgentSuite/AGENTS.md` before working here.
If the checkout is elsewhere, locate `AgentSuite/AGENTS.md` beside this repository's main checkout.
The shared `dtp` and `tdtp` definitions, authorization, and installed result apply in every project and worktree; local lane details do not redefine them.
@~/GIT/AgentSuite/AGENTS.md
<!-- AgentSuite:reference:end -->

- A small Python script, `llm.py`, that sends one message to a llama.cpp binary, with a sentence memory in `llm/vector/store.py`.
- It does not run as committed: `VECTOR_DIR`, `LLAMA_BIN` and `MODEL_PATH` at the top of `llm.py` are empty. Fill them in locally and do not commit the values.
- `VECTOR_DIR` must be the folder that holds `store.py` (`llm/vector`): `llm.py` imports `store` from it, and the memory is written there as `store.pkl`.
- `*.pkl`, `*.gguf` and `models` are ignored by Git; memories and model files stay out of the repository.
- Nothing reads `llm/config.json`, `llm/raw/memory.txt` or `llm/vector/store.json`.
- The embedding model loads with `local_files_only=True`, so it must already be cached. The empty store assumes its 768 dimensions; change both together.
- There are no tests. `python3 -m py_compile llm.py llm/vector/store.py` checks the syntax without torch or a model.
- `llm.py` is indented with spaces and `store.py` with tabs; keep each file as it is.
