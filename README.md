# Agentic Recipe

中文菜谱检索与多轮菜单规划助手。用户可以分几轮补充食材和忌口，临时换菜，或查询某道菜的做法。每道菜都带有可回查的 `recipe_id`，配料和步骤直接取自检索记录。

**[72 秒终端演示](docs/demo/phase1.mp4) · [Phase 1 设计与验收](docs/phase1.md) · [Phase 1.5 评测报告](docs/phase1.5.md) · [技术方案](docs/agent-design.md) · [交付进度](docs/roadmap.md)**

## 先跑一段对话

在仓库根目录使用 Python 3.10+ 和启用 FTS5 的 SQLite。默认模式只用 Python 标准库和随包提供的 [24 道自写菜谱](src/agentic_recipe/recipe_agent_v3/recipe_agent/demo_recipes.json)。无需 API Key、模型、GPU 或外部菜谱库。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
agentic-recipe --demo
```

Windows PowerShell 用 `.venv\Scripts\Activate.ps1` 激活环境。若只想离线体验，直接在源码目录执行 `python src/agentic_recipe/recipe_agent_v3/main.py --demo`，可以跳过安装。

| 用户输入 | 这轮应看到什么 |
| --- | --- |
| 推荐一道菜 | 先问冰箱里有什么，不调用检索 |
| 家里有黄瓜，我不吃花生 | 恢复上一轮请求，推荐蒜香拍黄瓜 `#102` |
| 换一个，也不要蒜 | 保留花生限制，排除旧 ID，返回姜醋黄瓜 `#103` |
| 我不吃葱，番茄炒蛋怎么做？ | 跳过含葱的 `#105`，保留同名做法 `#106` |
| 我不吃鸡蛋，番茄炒蛋怎么做？ | 两种做法都冲突，说明原因，不返回菜谱 |

直接执行 `agentic-recipe` 进入交互模式。用 `/reset` 清空会话，`exit` 退出。也可以把多轮输入写在同一条命令里。

```bash
agentic-recipe -q "推荐一道菜" -q "家里有黄瓜，我不吃花生" -q "换一个，也不要蒜" --json
```

`--json` 每轮输出一行，菜谱在 `dishes`，追问或无解说明在 `reply`。默认退出即清空。传入 `--session-file outputs/session.json` 可以跨进程恢复，文件会保存这段对话的食材、忌口和历史 ID。

## 回归结果

| 评测范围 | 对话通过 | 轮次通过 | 原始记录 |
| --- | ---: | ---: | --- |
| 固定候选，改动前 `47ff1e9` | 6 / 12 | 11 / 17 | [原始回放](docs/examples/dialogue-baseline.json) |
| 固定候选，Phase 1 | **12 / 12** | **17 / 17** | [逐题结果与差异](docs/reports/phase1-fixed.json) |
| SQLite FTS5，Phase 1 | **10 / 10** | **17 / 17** | [真实检索记录](docs/reports/phase1-fts.json) |

[固定候选题单](evals/datasets/regression/dialogue.jsonl)隔离对话逻辑，定位了新增忌口漏记、虚构食材、人数误判和时间词误路由等问题。[FTS 题单](evals/datasets/regression/retrieval.jsonl)独立运行，实际执行 13 次全文检索，检查来源 ID、同名菜、无结果和换菜。两组均为手写回归用例，未调用生成模型，不能据此推断开放域准确率。

```bash
recipe-eval --validate
python -m pytest -q
recipe-eval --mode fixed --baseline docs/examples/dialogue-baseline.json --report outputs/fixed.json
recipe-eval --mode fts --report outputs/fts.json
```

本地有 `47ff1e9` 的 Git 历史时，还可以执行 `python scripts/verify_baseline.py`，直接用旧代码核对修复前的每一轮。普通评测无需历史提交。[CI](.github/workflows/ci.yml) 对这两套题要求全部通过，并上传 JSON 和 Markdown。

## Phase 1.5 · 为下一轮开发准备验收题

新增 63 个 Phase 2 场景，首次严格回放通过 **45/63**。另有 30 个开发样例，通过 **21/30**。两组都用于发现待修问题，未经过独立人工复核。[评测工作区](evals/README.md)提供题单、[标注规范](docs/annotation-guideline.md)和[评分规则](docs/evaluation-design.md)。

```bash
recipe-eval --suite phase2 --case-id T11 --report outputs/T11.json
recipe-eval --suite phase2 --report outputs/phase2.json --markdown outputs/phase2.md
```

当前严格验收会写出报告并返回 `1`。例如 T11 模拟工具返回一个不存在的菜谱 ID，暴露了菜单提交前缺少来源校验的问题。CI 对 Phase 2 逐轮检查新增失败。已知问题仍在报告中显示，开发集只参与格式和数据划分检查。见[首次验收结果和修复顺序](docs/phase1.5.md)。

## 模块和限制

| 入口 | 职责 |
| --- | --- |
| [对话与状态](src/agentic_recipe/recipe_agent_v3/recipe_agent/agent.py) | 先合并本轮限制，再追问、恢复任务、查做法或换菜 |
| [检索](src/agentic_recipe/recipe_agent_v3/recipe_agent/rag_store.py) | 使用食材和做法两类视图。保留同名候选，按 ID 回取原文 |
| [忌口过滤](src/agentic_recipe/recipe_agent_v3/recipe_agent/food_filter.py) | 核对菜名、配料和步骤，再对可用候选按菜名去重 |
| [评测器](src/agentic_recipe/recipe_agent_v3/README_agent_eval.md) | 每段会话独立初始化，记录每轮状态、输出、调用数与失败原因 |

当前 CLI 使用规则和小型词表，支持整轮换菜。菜单可包含库存之外的辅料，忌口匹配不能提供过敏安全保证。指定位置换菜、按步骤追问、完整 Harness、Skills 与 Web 前端仍在[后续计划](docs/roadmap.md)中。

## 可选模型和历史实验

- `python -m pip install .` 安装轻量运行版。`.[eval]` 安装评测所需的 JSON Schema 校验库，`.[test]` 同时安装评测依赖和 pytest。`.[full]` 增加 v3 模型推理、向量检索和 HTTP 依赖。完整模式需要另备同一批次的 SQLite、FAISS、元数据、嵌入模型和 Qwen 权重，详见 [v3 说明](src/agentic_recipe/recipe_agent_v3/README.md)。
- [多视图索引构建](src/agentic_recipe/RAG/build_rag_index_sqlite_faiss.py)、[早期整篇检索](src/agentic_recipe/build_rag_index.py)、[训练脚本](src/agentic_recipe/training/)和[配置](config/default_config.json)保留用于研究。早期索引格式与 v3 不通用。训练另需语料和相应依赖，Phase 1 未复跑 SFT、GRPO 或全量模型实验。
