# Agentic Recipe

中文菜谱检索与多轮菜单规划助手。用户可以分几轮补充食材和忌口，临时换菜，或查询某道菜的做法。每道推荐菜都带有可回查的 `recipe_id`，配料和步骤直接取自检索记录。改做建议单独标注原菜谱与变更步骤。

**[Phase 4 产品与实验](docs/phase4.md) · [Phase 3.8 可靠性与模型对照](docs/phase3.8.md) · [Phase 3.7 菜谱知识与分级评测](docs/phase3.7.md) · [Phase 3.6 自适应检索与消融](docs/phase3.6.md) · [Phase 3.5 下厨房检索](docs/phase3.5.md) · [Phase 3 技能与实测](docs/phase3.md) · [Phase 2.5 个人记忆](docs/phase2.5.md) · [Phase 2 Harness 验收](docs/phase2.md) · [72 秒终端演示](docs/demo/phase1.mp4) · [Phase 1 设计与验收](docs/phase1.md) · [Phase 1.5 评测报告](docs/phase1.5.md) · [技术方案](docs/agent-design.md) · [交付进度](docs/roadmap.md)**

## 打开知味厨房

在仓库根目录使用 Python 3.10+，执行以下命令后打开 [本地页面](http://127.0.0.1:8000/)。网页随 Python 包一起安装，无需 Node、外部 API 或模型密钥。

```bash
python -m pip install -e '.[api]'
python -m uvicorn agentic_recipe.recipe_agent_v3.recipe_agent.api:app --host 127.0.0.1 --port 8000 --workers 1
```

点「配菜单」，把第二道换掉，再点「撤销换菜」。用「做法与原文」核对引用步骤，用「执行轨迹」检查工具调用、过滤和耗时。个人档案默认只在当前会话有效。

![知味厨房的本地对话页面](docs/demo/phase4/home-1380.png)

[移动端菜单](docs/demo/phase4/menu-390.png) · [步骤证据](docs/demo/phase4/evidence-1380.png) · [执行轨迹](docs/demo/phase4/trace-390.png) · [七轮回放](docs/reports/phase4-demo.json)

**模式选择**　默认打开 24 道自写菜谱和规则执行器。可独立启用下厨房索引、个人记忆或本地 Qwen3 工具决策。真实库的 60 道开发题上，规则和模型增强组均通过 56 道，4B 的路由冲突少于 0.6B。基础演示保留速度更快的规则模式。[配置、成本、并发和失败归因](docs/phase4.md)说明适用范围与复现步骤。

## 从命令行跑一段对话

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

## 使用下厨房语料

新路径完整扫描了公开镜像的 1,550,151 行，选取 30,020 个菜名下的 57,370 份菜谱。镜像与初版未上传的文件是否相同仍无法核实。已安装轻量版的用户可以从仓库根目录运行下列命令，原始数据下载约 2 GB。已有索引可跳过前两行。

```bash
python scripts/fetch_corpus.py corpus
python -m agentic_recipe.RAG.corpus --verify-mirror
agentic-recipe --mode corpus -q '我不吃葱，番茄炒蛋怎么做'
```

`corpus` 默认启用中文 FTS5，沿用 Harness、个人记忆与菜单规划。在 64 道手写检索开发题上，中文分视图首位命中 51 题，融合检索前五命中 59 题。需要 BGE-M3、FAISS、融合或重排时，见[构建、六组实测与限制](docs/phase3.5.md)。真实库的改做功能需另建知识库，暂无可靠营养标签。原始数据、模型权重和索引保留在本地。

## 自适应检索与菜名澄清

准备好向量索引后，通过 `--mode corpus --retriever adaptive` 试用。输入“用可乐焖的鸡翅怎么做”，从候选里回复“第一个”，再问“第一道第一步是什么”。相似菜名需要确认后才会进入菜单。

在 64 道检索开发题上，前五命中 61 道，向量检索调用 16 次。Phase 3.6 在 60 个下厨房多轮与单轮开发任务中通过 55 个。独立留出题仍待复核。见[实验分组、失败案例与复现命令](docs/phase3.6.md)。

## 菜谱知识与食材替换

准备好下厨房语料索引后，在本地构建一次独立知识库。已有同版本知识库时跳过第一行。

```bash
python -m agentic_recipe.knowledge.catalog
agentic-recipe --knowledge-dir outputs/knowledge -q '凉拌黄瓜把香醋换成米醋'
python scripts/eval_knowledge.py --verify
```

新规则会区分明确冲突和来源不确定，两类都从硬限制候选中排除。默认不加载知识库，指定目录后启用菜名归一化、语义候选重排和 277 份菜谱上的 305 条替换，支持凉拌调味与末步撒料。规则覆盖有限，无法保证过敏安全。

在原 60 道开发题上，自适应检索加知识库通过 **56/60**。12 道澄清题按待复核草稿计算的首位命中从 10 道增至 12 道。独立留出集尚未冻结。详见[五道失败分析](docs/phase3.7.md)和[知识扩展、0.6B 与 4B 实测](docs/phase3.8.md)。

单独的演示库实验中，先查候选是否可行，两种模型都从 21/28 提高到 28/28，模型调用从 24 次降至 15 次。该策略在分析这批开发题后设计。运行 `python -m scripts.assess_reliability` 可核对[配对报告](docs/reports/phase3.8.json)。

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

## Phase 1.5 · 冻结回归场景

新增 63 个 Phase 2 场景，首次严格回放通过 **45/63**。另有 30 个开发样例，通过 **21/30**。两组都用于发现待修问题，未经过独立人工复核。[评测工作区](evals/README.md)提供题单、[标注规范](docs/annotation-guideline.md)和[评分规则](docs/evaluation-design.md)。

```bash
recipe-eval --suite phase2 --case-id T11 --report outputs/T11.json
recipe-eval --suite phase2 --report outputs/phase2.json --markdown outputs/phase2.md
```

[首次验收](docs/phase1.5.md)中 T11 模拟检索工具返回未知 ID。Phase 2 增加原库回查，拒绝提交该菜单。当前 CI 对 fixed、fts、phase2 和 memory 均要求全部通过，并重放 Phase 2 和个人记忆的逐轮决策。

## Phase 2 · 试试保留、替换和追问

```bash
agentic-recipe --trace-file outputs/turns.jsonl \
  -q '有黄瓜、番茄和鸡蛋，不吃花生，两个人吃，推荐两道菜' \
  -q '保留第一道，第二道换成番茄豆腐汤，也不要蒜' \
  -q '第二道第几步放盐？'
```

第一轮得到 `#104` 和 `#106`，第二轮保留 `#104` 并换入 `#107`，第三轮按 ID 回查番茄豆腐汤第 2 步。加上 `--json` 可查看状态版本、菜品位置、缺料、步骤证据和追踪 ID。

在相同演示库上，[Phase 2 回归](docs/reports/phase2.json)通过 **63/63 个场景、121/121 轮**，比[首测](evals/baselines/phase2.json)多通过 18 个场景。固定候选回放的实际 SQLite 查询为 0。[开发集](docs/reports/phase2-dev.json)通过 30/30，已用于调试。独立留出集尚未冻结。完整索引的模型实验见 [Phase 4](docs/phase4.md)。见[执行预算、失败恢复、HTTP 幂等验证与回放命令](docs/phase2.md)。

## Phase 2.5 · 换个会话，记住谁在吃饭

默认使用匿名会话。用一个新的本地 SQLite 文件执行下面三个独立进程，观察同一人的忌口与偏好如何改变选菜。

```bash
agentic-recipe --memory-db outputs/demo.sqlite3 --user-id alice -q '我对花生过敏' -q '我喜欢蒜'
agentic-recipe --memory-db outputs/demo.sqlite3 --user-id alice -q '/memory' -q '我有黄瓜，推荐一道菜'
agentic-recipe --memory-db outputs/demo.sqlite3 --user-id bob -q '/memory' -q '我有黄瓜，推荐一道菜'
```

Alice 再次启动后得到蒜香拍黄瓜 `#102`。Bob 的档案为空，得到花生拌黄瓜 `#101`。用 `/reset` 重置当前会话，用 `/forget` 并确认清空个人记录。CLI 适用于可信本机，档案以明文存放。详见[冲突规则与 HTTP 配置](docs/phase2.5.md)。

[记忆回归](docs/reports/phase2.5.json)通过 **75/75 个场景、203/203 轮**。在其中 50 轮可检查答案的跨会话请求上，仅切换同一人是否共享档案，回答通过数从 **17 增至 50**。[对照结果](docs/reports/phase2.5-comparison.json)来自合成题和演示库，尚未使用独立留出集。

## Phase 3 · 检索、菜单规划与菜谱改做

```bash
agentic-recipe -q '马铃薯丝怎么做'
agentic-recipe --planner beam --json -q '有鸡蛋、番茄和土豆，准备三道菜，尽量少买'
agentic-recipe --json -q '把蒜香拍黄瓜里的蒜换成姜'
```

[三个技能](src/agentic_recipe/recipe_agent_v3/recipe_agent/skills/)通过同一入口调用工具。规划可选 `greedy`、`beam` 和 `exact`。默认保留原库存顺序，明确要求少买时穷举有限候选池。改做支持五项有来源的规则，输出建议并保留原菜单。

- [120 个规划场景](docs/reports/phase3-planners.json)中有 119 个有解。Beam Search 有 114 个达到限定候选池的最优值，贪心为 88 个。
- [Qwen3 本地消融](docs/phase3.md)保留四种实验协议。规则路由且限制输出 ID 时，按需加载说明通过 14/28 题，加上脚本建议后通过 21/28 题。无约束模型路由表现较差。全部采用合成题，未验证真实用户效果。

## 模块和限制

| 入口 | 职责 |
| --- | --- |
| [Harness](src/agentic_recipe/recipe_agent_v3/recipe_agent/harness.py) | 共用逐轮入口，隔离状态变更，限制工具调用，校验后提交并生成 Trace |
| [对话与状态](src/agentic_recipe/recipe_agent_v3/recipe_agent/agent.py) | 先合并本轮限制，再追问、恢复任务、查做法或换菜 |
| [个人记忆](src/agentic_recipe/recipe_agent_v3/recipe_agent/memory.py) | 合并长期与临时限制、处理冲突、按偏好与显式反馈排序 |
| [检索](src/agentic_recipe/recipe_agent_v3/recipe_agent/rag_store.py) | 使用食材和做法两类视图。保留同名候选，按 ID 回取原文 |
| [忌口过滤](src/agentic_recipe/recipe_agent_v3/recipe_agent/food_filter.py) | 核对菜名、配料和步骤，再对可用候选按菜名去重 |
| [评测器](src/agentic_recipe/recipe_agent_v3/README_agent_eval.md) | 每段会话独立初始化，记录每轮状态、输出、调用数与失败原因 |

默认模式使用规则和小型词表，支持整轮换菜、按位置替换、撤销与追问。菜单可包含库存之外的辅料，忌口匹配不能提供过敏安全保证。完整索引与 Web 对话已接入。留出复核和后续工程工作见[交付清单](docs/roadmap.md)。

## 可选模型和历史实验

- `python -m pip install .` 安装轻量运行版。`.[eval]` 安装评测所需的 JSON Schema 校验库，`.[test]` 同时安装评测依赖和 pytest。`.[full]` 增加 v3 模型推理、向量检索和 HTTP 依赖。完整模式需要另备同一批次的 SQLite、FAISS、元数据、嵌入模型和 Qwen 权重，详见 [v3 说明](src/agentic_recipe/recipe_agent_v3/README.md)。
- [多视图索引构建](src/agentic_recipe/RAG/build_rag_index_sqlite_faiss.py)、[早期整篇检索](src/agentic_recipe/build_rag_index.py)、[训练脚本](src/agentic_recipe/training/)和[配置](config/default_config.json)保留用于研究。早期索引格式与 v3 不通用。训练另需语料和相应依赖，Phase 1 未复跑 SFT、GRPO 或全量模型实验。
