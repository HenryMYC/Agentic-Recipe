# v3 运行入口

[自适应检索](../../../docs/phase3.6.md)用 `--retriever adaptive` 或 `RECIPE_RETRIEVER=adaptive` 开启。做法查询未精确命中时，先请求用户确认相似菜名。需准备 BGE-M3 与对应向量文件。

[下厨房语料](../../../docs/phase3.5.md)构建后可用 `agentic-recipe --mode corpus` 或 `RECIPE_MODE=corpus`。`--retriever` 与 `RECIPE_RETRIEVER` 可选 `raw`、`chinese`（默认）、`dense`、`hybrid` 和 `rerank`。

从[仓库根目录](../../../README.md)执行以下命令。默认 `fts` 使用内存 SQLite，默认会话互相独立。`main.py` 与 [评测器](README_agent_eval.md) 通过 [runtime.py](recipe_agent/runtime.py) 选择检索和模型依赖，共用 [run_turn](recipe_agent/harness.py)，保留 [agent_step](recipe_agent/agent.py) 字符串接口。

技能由 [注册表](recipe_agent/skills/__init__.py) 按任务加载。CLI 的 `--planner` 与 HTTP 的 `planner` 均支持 `auto`、`greedy`、`beam`、`exact`。参见 [三种算法、改做建议与模型实验](../../../docs/phase3.md)。

个人模式须配对传入 `--memory-db` 和 `--user-id`。同一用户可以在多个独立会话中共享显式忌口、偏好和菜谱反馈。查看、纠错、清空记录与 HTTP 令牌配置见 [Personal Memory 开发文档](../../../docs/phase2.5.md)。

```bash
python -m pip install -e '.[test]'
python -m agentic_recipe --demo
agentic-recipe --session-file outputs/session.json
agentic-recipe -q "我不吃葱，番茄炒蛋怎么做？" --json
```

`--demo` 始终运行独立的五轮内存会话。`-q` 可重复，按顺序在同一会话执行。交互模式可用 `/reset` 和 `exit`。`--log-file` 可选，日志和会话文件可能含用户输入，避免上传。

## 完整模式

适用于已准备好 v3 多视图索引与模型的环境。下方为配置示例，Phase 1 在 CPU 路径验收，未运行完整模型。

```bash
python -m pip install -e '.[full]'
agentic-recipe --mode full \
  --model-path Qwen3-0.6B \
  --emb-model src/agentic_recipe/RAG/bge-m3 \
  --db-path src/agentic_recipe/RAG/rag_out/rag.db \
  --faiss-path src/agentic_recipe/RAG/rag_out/qv_faiss.index \
  --meta-path src/agentic_recipe/RAG/rag_out/qv_index_meta.json
```

- 模型目录需含可加载的 tokenizer 和因果语言模型。`--emb-model` 应与建库模型一致，省略时默认 `BAAI/bge-m3`，可能触发下载。
- SQLite、FAISS 和索引元数据由[同一构建器](../RAG/build_rag_index_sqlite_faiss.py)生成。`recipes`、`query_views` 和 `query_views_fts` 必须存在。不要混用整篇菜谱的向量索引。
- 旧版下划线参数仍可用。仅指定外部路径时自动选择完整模式，缺少资产会报错。未显式指定模型或路径时，CLI 默认使用演示库。
- [FastAPI 服务](recipe_agent/api.py)默认运行示例库，可单独安装 `.[api]`。设置 `RECIPE_MODE=full` 或配置模型路径环境变量会切换至完整模式，路径可由 `MODEL_PATH`、`DB_PATH`、`FAISS_PATH`、`META_PATH`、`EMB_MODEL` 覆盖。参见 [HTTP 契约与示例](../../../docs/phase2.md)。
