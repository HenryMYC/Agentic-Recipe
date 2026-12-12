Agentic recipe pipeline for XiaChuFang Corpus (1.52M Chinese recipes). Implements offline prep (cleaning, RAG index, SFT/GRPO datasets) and online serving (RAG + rerank + personalized Qwen3-0.6B LoRA policy).

## Quickstart
- Create venv and install deps: `pip install -r requirements.txt`
- Prepare local paths in `config/default_config.json` (dataset path, cache/output dirs).
- Build RAG index (sampling optional): `python -m agentic_recipe.build_rag_index --sample-rate 0.2 --limit 200000`
- Create SFT dataset (with persona enrichment): `python -m agentic_recipe.sft_dataset --sample-rate 0.2 --limit 50000`
- Create GRPO tasks: `python -m agentic_recipe.grpo_tasks --limit 20000`
- LoRA SFT on Qwen3-0.6B: `python -m agentic_recipe.training.sft --config config/default_config.json`
- GRPO finetune on top of SFT: `python -m agentic_recipe.training.grpo --config config/default_config.json`
- Serve agent (LangChain-style with RAG + rerank): `python -m agentic_recipe.agent --config config/default_config.json --query "来一道低脂无花生的家常菜"`

## Layout
- `data/recipe_corpus_full.json` — raw line-delimited JSON corpus (1.52M recipes).
- `config/default_config.json` — editable paths and hyperparameters.
- `src/agentic_recipe/` — code modules.

## Pipeline sketch (matches the requested architecture)
Offline:
1) Clean/standardize corpus -> structured recipes.
2) Build FAISS index with BGE-M3 embeddings; store doc metadata for rerank.
3) SFT dataset (instruction + personalized context + target recipe answer).
4) GRPO tasks (state + question) with rule/LLM reward hooks.
5) Train Qwen3-0.6B with LoRA SFT -> GRPO refine -> final policy weights.

Online:
- Controller decides when/what to retrieve -> `tool_rag_search`.
- RAG: BGE-M3 vector coarse rank + LLM reranker.
- Generator: Qwen3-0.6B-SFT-GRPO merges user profile + retrieved docs -> response with recs/steps/substitutions.

## Notes
- No frontend required.
- Code streams the JSON to avoid loading 2GB into memory.
- All files are ASCII; extend configs as needed.
- Indexing 1.5M docs needs >16GB RAM/GPU; start with `--sample-rate 0.05` to sanity-check the flow.
