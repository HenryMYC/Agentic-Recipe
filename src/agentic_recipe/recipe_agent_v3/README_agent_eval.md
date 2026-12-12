# Agent evaluation (integration)

This harness runs **multi-turn** conversations through your `recipe_agent.agent.agent_step` and checks:

- memory updates: `taboos`, `pantry`
- retrieval behavior: whether RAG search is called when expected
- output sanity: JSON contains `dishes`, dish count, unique dish names
- swap behavior: `used_recipe_ids` grows when user says "换一个"

## Run

From repo root:

```bash
python eval_agent.py \
  --cases agent_eval_cases.jsonl \
  --model_path ./Qwen3-0.6B \
  --emb_model_name ./src/agentic_recipe/RAG/bge-m3 \
  --db_path ./src/agentic_recipe/RAG/recipes_fts.sqlite \
  --faiss_index_path ./src/agentic_recipe/RAG/recipes_faiss.index \
  --meta_path ./src/agentic_recipe/RAG/recipes_meta.jsonl \
  --deterministic
```

It writes a JSON report to `agent_eval_report.json`.

## Extending cases

Each line is a JSON object:

```json
{
  "case_id": "menu_two_dishes",
  "init_state": {"taboos":["猪肉"],"pantry":["鸡翅","牛排"]},
  "turns": [
    {"user":"...","checks":{"dish_count_equals":2,"dishes_unique_names":true}}
  ]
}
```

Supported checks (per turn):
- `no_retrieval: true`
- `min_retrieval_calls: int`
- `dish_count_equals: int`
- `dishes_unique_names: true`
- `output_contains: "substring"`
- `state_pantry_contains: ["..."]`
- `state_taboos_contains: ["..."]`
- `pending_slots_equals: ["pantry","taboos"]`
- `last_task_intent_equals: "menu"|"how_to"|...`
- `used_recipe_ids_min_size: int`
