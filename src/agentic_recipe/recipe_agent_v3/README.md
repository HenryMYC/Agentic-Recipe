# Recipe RAG Agent (Refactored v3)

This is a refactored, engineering-focused version of your original `rag_menu_agent_4layer_v2.py`.

Key improvements:
- **Deterministic control flow**: `provide_info` will **never drop** the previous task; it resumes the last task automatically.
- **Hard guardrails**:
  - taboo filtering happens at the **tool layer** (before LLM selection)
  - final `ingredients/steps` are taken from retrieved recipes (no LLM hallucinated steps)
- **Robust JSON LLM calls** with retries (router + selector)
- **Modular code**: split into `router/llm/rag/state/agent`

## Folder layout

- `main.py` : CLI entrypoint
- `recipe_agent/`
  - `agent.py` : core agent pipeline
  - `llm.py` : LLM wrappers + JSON retry
  - `prompts.py` : router/selector prompts
  - `rag_store.py` : SQLite+FAISS hybrid retrieval
  - `food_filter.py` : taboo keyword guardrails
  - `state.py` : dialogue state + persistence
  - `utils.py` : helpers / regex slot fallback

## Install dependencies

> Note: Torch/FAISS wheels depend on your OS/GPU. Install them the way you usually do in your environment.

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py ^
  --model_path "E:/Agentic recipe/Qwen3-0.6B" ^
  --db_path "../RAG/rag_out/rag.db" ^
  --faiss_path "../RAG/rag_out/qv_faiss.index" ^
  --meta_path "../RAG/rag_out/qv_index_meta.json" ^
  --emb_model "BAAI/bge-m3" ^
  --session_file "session_state.json" ^
  --log_file "agent_trace.log"
```

- `--session_file` optional: saves/restores pantry/taboos/used_recipe_ids/last_task
- `--log_file` optional: logs router/selector raw outputs for debugging

## Output format

Tasks (menu/how_to/health/rag_qa) output JSON string:

```json
{
  "dishes": [
    {
      "name": "...",
      "reason": "...",
      "ingredients": ["..."],
      "steps": ["..."]
    }
  ]
}
```

Non-task replies (clarification, chitchat) are plain text.

## Notes

- Taboo matching uses a small synonym map (see `recipe_agent/food_filter.py`).
  Extend it for better safety (e.g. vegan, gluten, alcohol, etc.).
