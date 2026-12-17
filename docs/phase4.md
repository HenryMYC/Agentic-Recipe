# Phase 4 · 产品化与完整 Agent 交付

[使用与部署](#运行知味厨房) · [系统设计](#一次请求的执行边界) · [开发集实验](#模型是否值得默认开启) · [性能](#性能与成本) · [复现](#复现与回归) · [素材说明](phase4-assets.md)

本页保留 `0.4.0` 的实验与性能快照，起点为 `e8af614`。[0.4.1 整合记录](review-0.4.1.md)列出后续修复与复测。命令行、HTTP 与浏览器共用一个 Harness。浏览器支持记录库存和忌口、配菜单、换菜与撤销、改做、追问、核查来源和查看执行轨迹。

**交付选择**　默认使用自写菜谱与规则。可独立更换语料、记忆后端和生成模型。Qwen3 负责受限的任务路由和候选选择，程序负责事实与状态。两种规模的模型都实际改变过选菜结果，完整开发题通过数与规则持平。当前先保留可复现、低延迟的默认配置。

![知味厨房桌面入口](demo/phase4/home-1380.png)

## 运行知味厨房

在仓库根目录使用 Python 3.10+ 和带 FTS5 的 SQLite。服务仅绑定本机，使用一个进程。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[api]'
export RECIPE_TRACE_FILE=outputs/phase4/http-events.jsonl
python -m uvicorn agentic_recipe.recipe_agent_v3.recipe_agent.api:app --host 127.0.0.1 --port 8000 --workers 1
```

打开 [首页](http://127.0.0.1:8000/) 或 [接口文档](http://127.0.0.1:8000/docs)。点击「配菜单」后，第二道点「换一道」，再点「撤销换菜」。点「追问步骤」核对当前版本，点「做法与原文」对照原始配料与引用。新建对话，选择「换食材」查看改做与原始步骤的区别。

[手机菜单](demo/phase4/menu-390.png) · [菜谱原文](demo/phase4/evidence-1380.png) · [执行轨迹](demo/phase4/trace-390.png)

### 真实库、模型与个人模式

以下均为可选项，在启动服务前设置。下厨房语料、索引、模型权重和个人数据不进入 Git。

| 需求 | 启用方式 | 依赖及边界 |
| --- | --- | --- |
| 真实菜谱 | `RECIPE_MODE=corpus`、`RECIPE_CORPUS_DIR=outputs/xcf` | [Phase 3.5](phase3.5.md) 的本地索引，默认中文 FTS5 |
| 标准菜名与真实库替换 | `RECIPE_KNOWLEDGE_DIR=outputs/knowledge` | [知识库](phase3.7.md) 指纹须与当前语料匹配，覆盖范围见 [Phase 3.8](phase3.8.md) |
| 含向量的自适应检索 | `RECIPE_RETRIEVER=adaptive` | 主进程需要 [BGE-M3、FAISS 与检索环境](phase3.6.md) |
| 本地模型 | `RECIPE_AGENT_MODEL` 指向 MLX 权重，`RECIPE_AGENT_PYTHON` 指向 MLX 解释器 | 在 Apple Silicon 实测。仅支持 `fts` 与 `corpus`。可和纯 CPU 检索组合 |
| 个人模式 | 同时配置 `RECIPE_MEMORY_DB` 与 `RECIPE_USER_TOKENS` | 每人独立的高熵访问令牌，详见[档案与冲突规则](phase2.5.md)。明文 SQLite 只供可信本机使用 |

真实库与本地模型可以按下面的方式一起启动。先按 [Phase 3](phase3.md) 准备 MLX Python 与小模型，按 [Phase 3.8](phase3.8.md) 准备大模型。主环境无需导入 MLX。停用模型时移除 `RECIPE_AGENT_MODEL` 并重启。

```bash
export RECIPE_MODE=corpus
export RECIPE_CORPUS_DIR=outputs/xcf
export RECIPE_KNOWLEDGE_DIR=outputs/knowledge
export RECIPE_AGENT_MODEL=outputs/phase38/model
export RECIPE_AGENT_PYTHON=outputs/phase3/llm/bin/python
export RECIPE_AGENT_TIMEOUT=12
python -m uvicorn agentic_recipe.recipe_agent_v3.recipe_agent.api:app --host 127.0.0.1 --port 8000 --workers 1
```

命令行可单独指定模型。`--agent-timeout` 以秒为单位，包含模型队列等待。CLI 的语料路径用命令行参数指定。

```bash
agentic-recipe --corpus-dir outputs/xcf --knowledge-dir outputs/knowledge \
  --agent-model outputs/phase3/model --agent-python outputs/phase3/llm/bin/python \
  --json -q '推荐两道菜' -q '土豆、牛肉' -q '第二道换一个' -q '撤销'
```

个人模式可在本地终端生成测试令牌，输入页面连接框。账号切换前先退出。浏览器只在本页内存持有令牌和对话，刷新后需要重新连接。重置对话会删除该会话，清除长期档案要另发「清空个人记忆」并二次确认。

```bash
export RECIPE_MEMORY_DB=outputs/private/profile.db
export RECIPE_USER_TOKENS="$(python -c 'import json,secrets; print(json.dumps({"local":secrets.token_urlsafe(32)}))')"
python -c 'import os,json; print(json.loads(os.environ["RECIPE_USER_TOKENS"])["local"])'
```

令牌不要发给他人或写入仓库。若不使用个人模式，同时取消这两个变量。访客的会话 ID 等同于临时访问凭据，页面使用随机 UUID。不要用公开示例 ID 存储真实饮食信息。

## 一次请求的执行边界

1. **进入会话**　[HTTP 适配器](../src/agentic_recipe/recipe_agent_v3/recipe_agent/api.py) 按服务端身份和会话 ID 定位状态。[会话锁](../src/agentic_recipe/recipe_agent_v3/recipe_agent/sessions.py)覆盖版本检查、重复请求识别、执行和发布。不同会话可同时推进。个人档案通过 SQLite 乐观版本检查处理跨会话写冲突。
2. **读取上下文**　[Harness](../src/agentic_recipe/recipe_agent_v3/recipe_agent/harness.py)解析澄清、位置指代、记忆命令和本轮限制。明确的确认、撤销、按位置换菜和步骤追问直接按已有状态执行。模型无法更改个人档案、放宽限制或选择任意工具。
3. **模型决策**　[决策器](../src/agentic_recipe/recipe_agent_v3/recipe_agent/decisions.py)由已解析的请求生成有限个 JSON 选项。`search_recipes` 对应查菜，`plan_menu` 对应规划，明确改做时可选 `adapt_recipe`，意图不明可选 `clarify`。隐含请求如「想学番茄炒蛋」可由模型触发查询。明确任务与模型冲突时以明确任务为准，原始动作仍在轨迹中。
4. **候选与技能**　查菜时保护完全匹配的菜名，近似结果需要确认。菜单先由规划器给出基线。库存规划会尝试逐项移除原选项再规划，替代组必须保持数量、覆盖、偏好和主料多样性，不能增加缺料种类。模型在合格组中选择 `get_recipe` 的 ID 数组。显式指定的求解器保留自身结果。改做必须命中经审核的原菜替换规则。
5. **回查与提交**　[工具运行时](../src/agentic_recipe/recipe_agent_v3/recipe_agent/tools.py)仍执行技能白名单、最多 8 次工具调用、默认单次 5 秒读超时与一次可重试读错误恢复。最终按 ID 回查原文，逐项核对菜名、配料、步骤、忌口和菜单位次。生成模型不能自由编写菜谱事实。改做只返回独立建议，失败不发布新菜单，明确输入的限制仍可生效。
6. **呈现与追踪**　Web 只调用同源 HTTP。聊天、菜谱证据、改做建议和执行摘要分开显示。用户及菜谱字符串通过文本节点呈现。浏览器断线后使用相同请求体重试，服务明确返回 `error` 后的「重新执行」会创建新的请求。

[模型进程](../src/agentic_recipe/recipe_agent_v3/recipe_agent/generator.py)启动时校验本地目录，在独立解释器内加载权重，环境变量按允许清单传递。[受限解码](../src/agentic_recipe/recipe_agent_v3/recipe_agent/mlx_worker.py)对候选 JSON 分词，在分叉处贪心选择合法下一 Token，共同前缀批量处理，唯一剩余路径直接补齐。主进程再按完整串核对，拒绝多余参数、重复字段、布尔 ID 和未知 ID。非法协议重试一次，推理超时或工作进程异常则本轮降级，下一次按需重启。配置错误或首次加载失败会使启动报错。

### HTTP 契约

| 方法与路径 | 用途 |
| --- | --- |
| `GET /`、`GET /capabilities`、`GET /health` | Web 入口、可用模式与服务健康。`/health` 保持旧字段 |
| `POST /chat` | 请求包含 `text`、`session_id`、`request_id`、`expected_version`，可指定 `planner` 和 `render`。响应保留原字段，增加 `context`、`trace`、`closed` |
| `POST /profile` | 传入 `session_id`，只读查看库存、人数、档案事实、作用范围和版本，不推进对话 |
| `POST /evidence` | 传入同会话的 `trace_id`、`session_id` 与被引用的 `recipe_id`。返回原始步骤及 `step_ids`。改做来源标记 `original_before_edit` |
| `POST /reset` | 删除当前身份下这一个会话，并使此前的引用和重试缓存失效 |

个人模式的四个 POST 请求均使用 `Authorization: Bearer <token>`。下例用于访客演示。把响应中的 `trace_id` 代入第二个请求。

```bash
curl -s http://127.0.0.1:8000/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo-4","request_id":"q1","expected_version":0,"text":"番茄炒蛋怎么做"}'
curl -s http://127.0.0.1:8000/evidence -H 'Content-Type: application/json' \
  -d '{"session_id":"demo-4","trace_id":"<响应中的 trace_id>","recipe_id":105}'
```

- 同一会话缓存最近 64 个带请求 ID 的回答、最近 64 条来源引用。相同请求重放返回原响应。重复 ID 换内容、版本过期或限制变化返回 409。重放承诺仅限会话和缓存仍有效时。创建首轮时客户端也应提供会话 ID。
- 跨身份、跨会话或未引用的 ID 无法直接查库。日期、档案、忌口、索引变化时拒绝过期引用，读取前后复查。原菜与当前限制冲突也拒绝展示。
- 单进程最多保留 256 个会话。空闲一小时后按访问清理，正在执行或等待同一锁的会话不会被清理。满载返回 503。共享索引的读取仍由一个专用线程串行处理，最多容纳 8 个进行中和排队的读取。旧 `full` 路径仍串行保护共享模型。

## 模型是否值得默认开启

**本次开发题上，没有观察到端到端净增益。** 规则执行器已能处理明确意图。4B 比 0.6B 少发生 22 次路由冲突，但四个完整执行组都在相同的四道澄清题上失败。实际应用中可按机器与需求启用模型，不能把任务成功全部归功于模型。

[逐题输出、候选指纹和版本](reports/phase4-agent.json) · [原题单](../evals/datasets/experiments/agent36.json) · [格式诊断](reports/phase4-format.json) · [实验代码](../scripts/eval_product.py)

**协议**　使用 57,370 条下厨房代表菜谱、同一知识库、BGE-M3 和 FAISS。先用规则路径记录 56 个不同请求键的实际候选，键包含查询、视图和 K。冻结时按键深拷贝，拒绝未记录查询。来源核验始终查原库。再关闭候选回放运行实时检索。A 没有召回，单独测一次。B、C、D、E、R 在共同单轮任务上的首轮候选 ID 一致。完整组的冻结和实时结果中，首轮候选、澄清建议、最终 ID 与逐题成败均一致。

| 组别 | 处理方式 | 24 题基础检查 | 24 题带证据严格检查 | 60 题完整验收 |
| --- | --- | ---: | ---: | ---: |
| A | 0.6B 直接输出菜名与食材 | 0/24 | 不适用 | 未运行 |
| B | 0.6B 读候选摘要，自由输出 ID，按选中 ID 取原文评分 | 3/24 | 3/24 | 未运行 |
| C | 0.6B 受限调用、状态、工具校验和回退，关闭模型技能提示 | 24/24 | 24/24 | 56/60 |
| D | C 加技能描述和按需载入的选择说明 | 24/24 | 24/24 | 56/60 |
| E | D 换为 4B，执行框架保持相同 | 24/24 | 24/24 | 56/60 |
| R | 规则执行同一套领域函数，不调用生成模型 | 24/24 | 24/24 | 56/60 |

共同的 24 题来自 12 道查菜与 12 道库存配菜。基础检查覆盖格式、数量、菜名、库存覆盖与禁用词，A 无来源证明。B 以最多 8 项原料作为模型摘要，评分时使用完整来源。C 与 D 共用业务脚本，比较的是模型看到的技能说明。60 道题共 120 轮，还覆盖描述澄清、任务恢复与记忆，按整题所有轮通过计算。A/B 缺少相同的跨轮状态和证据协议，未给它们填入完整任务成绩。B 到 C 同时改变了解码、规划、校验和恢复，不能把差额归因给单个模块。

### 格式失败和任务失败分开看

[诊断脚本](../scripts/audit_product.py)重复生成 A/B 的 48 条回答。候选 ID 与回答哈希逐条相同后，仅移除覆盖全文的 Markdown 代码围栏，保持 JSON 内容和原评分规则。主报告保留严格结果。

| 组别 | 原始格式失败 | 仅去围栏后的格式失败 | 去围栏后的基础检查 | 去围栏后的严格检查 |
| --- | ---: | ---: | ---: | ---: |
| A | 24 | 1 | 14/24 | 不适用 |
| B | 14 | 4 | 5/24 | 5/24 |

A 的 23 条有效数组都带围栏。B 的 12 道查菜均召回标注 ID，仍有输出格式、数量或选择错误。若直接把 A 的严格零分解释为没有菜谱知识，会把解析协议和语义能力混淆。两组均只作离线实验，服务不会放行自由输出。

### 路由、执行和案例

| 实时组 | 路由冲突 / 模型路由 | 候选选择调用 | 工具成功 / 尝试 | 输入 / 输出 Token | 每题 P50 / P95 毫秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| R | 不适用 | 0 | 288/289 | 0 / 0 | 20.97 / 98.28 |
| C | 24/84 | 19 | 288/288 | 16,541 / 1,932 | 251.75 / 1,069.89 |
| D | 24/84 | 19 | 288/289 | 22,365 / 1,932 | 448.51 / 2,663.02 |
| E | 2/84 | 19 | 288/289 | 22,365 / 1,872 | 1,718.03 / 3,514.17 |

耗时为同题各轮 Harness 耗时之和，含工具重试，排除模型加载、离线判分与 HTTP。单次顺序运行，受机器负载与预热影响。R、D、E 的 013 均多了一次失败的工具尝试，最终完成，未从分母删除。模型输出 Token 包含受限 JSON 的确定性后缀，不能当成逐 Token 的 GPU 前向次数。

- **选择发生过变化**　032 的规则组输出 `[12237,31347]`，三组模型均输出 `[12237,77065]`。两种选择都通过。4B 还改变了 034、035、041 的最终 ID，未发生严格成败翻转。
- **未解决的澄清**　014、015、017、019 的首轮候选仍未命中原标注目标。模型没有权限绕过用户确认。以 014 为例，D 与 E 的前三个建议都是 `25678、26988、626613`。保留原标签，参见[逐题候选、第二轮恢复与归因](clarification-cases.md)和[菜名与变体分析](phase3.7.md)。本次没有新增成功题或新增失败题。
- **改做专项**　另外取替换表按 ID 和原料排序的前 6 条，各测一次允许和一次排除目标食材。R/C/D/E 各通过 12/12。C/D 的 12 次均需明确任务保护，E 无冲突。它是固定的功能抽查，与 60 题独立报告。完整 305 条规则的逐项检查见[本地测试](../tests/test_knowledge.py)。
- **泛化边界**　上述均是开发题和已知规则，未接触未冻结的留出任务。需要完成 [Phase 3.8 的独立复核](phase3.8.md)才能给出留出成绩。

## 性能与成本

[规则原始记录](reports/phase4-http.json) · [0.6B 原始记录](reports/phase4-mlx.json) · [批量编码](reports/phase4-encode.json) · [压测脚本](../scripts/bench_product.py)

Apple M1 Pro，8 核，16 GiB，Python 3.13.9。API 压测使用 FastAPI 0.168.0、HTTPX 0.29.0，在进程内通过 ASGI 发完整 JSON 请求。涵盖校验、排队、执行业务、响应序列化和客户端读取，无网络往返、TLS 或浏览器绘制。两组均用下厨房中文 FTS5 与知识库，避免把语义编码和生成耗时混在一起。每格预热后 24 次请求，四种请求各 6 次。串行对照在客户端统一排队，会话组请求各用独立会话，重放组复用上一组请求并比对原追踪 ID。

| 执行器 | 并发 | 串行 P95 毫秒 | 会话锁 P50 / P95 毫秒 | 会话组成功请求每秒 | 幂等重放 P95 毫秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 规则 | 1 | 29.32 | 2.53 / 28.46 | 80.67 | 1.38 |
| 规则 | 4 | 48.80 | 42.92 / 46.66 | 89.60 | 3.54 |
| 规则 | 8 | 97.28 | 85.64 / 87.33 | 92.97 | 5.44 |
| 0.6B | 1 | 410.94 | 154.63 / 448.00 | 4.29 | 1.81 |
| 0.6B | 4 | 950.68 | 407.84 / 799.94 | 5.04 | 3.19 |
| 0.6B | 8 | 1,664.72 | 814.20 / 1,631.47 | 4.93 | 5.94 |

每格返回有效菜单 24/24，未观察到请求超时。每个 0.6B 非重放格有 12 次模型回退，实际消耗 6,450 输入和 648 输出 Token，平均每成功请求 268.75 输入和 27 输出。重放只复用同会话同请求 ID 的结果，不重复计费。单模型执行仍串行，8 并发没有带来线性扩展。串行组是压力发生端的串行对照，不能据此声称线上改锁带来确定的百分比提升。

| 资源 | 初始化毫秒 | 首次请求或编码毫秒 | 进程峰值 RSS MiB |
| --- | ---: | ---: | ---: |
| 规则 API | 67.37 | 21.69 | 82.3 |
| 0.6B API | 2,518.09 | 259.48 | 主进程 77.7，子进程 666.2 |
| BGE-M3 | 9,383.56 | 472.74 | 2,954.2 |

初始化从创建应用或模型开始，不包含 Python 解释器启动。RSS 取系统高水位，主进程与子进程分开，无法代表整机峰值或完整的 Metal 显存。

**批量编码**　在相同 12 个澄清查询上，每种宽度重复 5 次。宽度 1、4、8 的整组中位耗时为 264.355、99.063、79.022 毫秒。与单条向量的最小余弦相似度为 0.999998。全命中内存缓存的中位数为 0.004 毫秒。实验只测编码，不包含向量搜索，也未在服务中启用跨用户查询缓存或在线合批。

**成本**　本地模型没有远程供应商账单，报告中的美元成本留空。需要做情景估算时同时设置 `RECIPE_INPUT_USD_PER_MILLION` 和 `RECIPE_OUTPUT_USD_PER_MILLION`。估算为输入输出各自的 Token 数乘对应单价后除以一百万。发生模型超时或用量不完整时保留空值。日志汇总用所有已计量调用的成本除以 `ok` 轮数，包含失败重试开销。一次成功回答可能是记忆确认，不能将每轮成本等同于完整多轮任务成本。

## 复现与回归

### 本地对话与轨迹

[自写库回放](reports/phase4-demo.json)和[真实库与 0.6B 回放](reports/phase4-parity.json)都从空会话开始，核对 CLI 与 HTTP 的状态、菜单、改做、提醒和步骤引用。共同经过七轮、一次重复换菜以及八次引用查询。

| 轮次 | 操作 | 演示库 | 下厨房索引 |
| --- | --- | --- | --- |
| 1 | 推荐两道菜 | 追问食材 | 追问食材 |
| 2 | 土豆、牛肉 | 109、114 | 726898、699772 |
| 3 | 第二道换一个 | 109、108 | 726898、1288089 |
| 4 | 撤销 | 109、114 | 726898、699772 |
| 5 | 第二道第 1 步 | 引用 114 | 引用 699772 |
| 6 | 改做黄瓜 | 蒜换姜，原菜 102 | 香醋换米醋，原菜 5064 |
| 7 | 番茄炒蛋怎么做，我不吃鸡蛋 | 无解 | 无解 |

```bash
python -m pip install -e '.[test,webtest]'
mkdir -p outputs/phase4
python scripts/replay_product.py --out outputs/phase4/demo.json
python scripts/replay_product.py --corpus --model outputs/phase3/model --out outputs/phase4/parity.json
python scripts/trace_summary.py outputs/phase4/http-events.jsonl
```

最后一条读取实际启动 HTTP 服务后产生的脱敏事件。默认不落盘。事件包含操作路径、状态码、追踪 ID、重放标记和服务端耗时，排除请求体、会话 ID、令牌、档案、原文与模型输入输出。重放计入 HTTP 时延，不重复计算模型、工具或状态变更。不要对整个 `/chat` 响应做访问日志。索引版本、过滤原因、任务和时间仍可能泄露使用特征，保留周期由部署者配置。CLI `--trace-file` 另有更细的离线结构，不能混用两种格式。

### 评测和压测

以下从仓库根目录运行。实验产物写到 `outputs`，避免直接覆盖已提交报告。真实库实验需要此前构建的全部本地资源。模型处理使用 MLX 0.32.5、mlx-lm 0.32.2，权重为 Qwen3-0.6B 和 Qwen3-4B 的 4bit 版本。检索环境使用 PyTorch 2.15.0、Transformers 4.57.6、FAISS CPU 1.16.1、NumPy 2.5.5。脚本和数据指纹随实验报告保存。

```bash
export PYTHONPATH=src:.
export HF_HUB_OFFLINE=1
# 在已准备自适应检索与 jsonschema 的环境中运行
python scripts/eval_product.py --out outputs/phase4/agent.json
python -m scripts.audit_product --study outputs/phase4/agent.json --out outputs/phase4/format.json
python scripts/bench_product.py --encode --out outputs/phase4/encode.json

# 在装有 API 与 httpx 的轻量环境中运行
python scripts/bench_product.py --out outputs/phase4/http.json
python scripts/bench_product.py --model outputs/phase3/model --out outputs/phase4/mlx.json
```

### 持续集成与本地验收

[CI](../.github/workflows/ci.yml) 的 Python 3.10 / 3.13 作业运行已有回归、七轮演示及公开结果重算。独立浏览器作业使用已安装的软件包启动临时 HTTP 服务和 Chrome，保存桌面及手机视口截图。无需真实语料或 GPU。验证报告检查输入指纹、候选配对、逐题统计、格式诊断、重试追踪 ID 和性能聚合，不重新生成本地模型结果。

```bash
python scripts/eval_product.py --verify
python -m scripts.audit_product --verify
python -m scripts.verify_product
python -m pytest -q
RECIPE_TEST_CORPUS=outputs/xcf RECIPE_TEST_KNOWLEDGE=outputs/knowledge python -m pytest -q
python -m playwright install chromium
python scripts/check_web.py --out outputs/phase4/screens
```

已有 Chrome 时可跳过下载，将可执行文件路径传给 `--chrome`。本地全量测试 388 项通过。未指定私有语料的干净环境通过 382 项，跳过 2 项，真实库参数化测试按可用数据收集。浏览器覆盖 1380 × 890 与 390 × 844 两种视口、档案切换、断线后相同请求重试。超时与子进程重启另用故障注入验证。手机视口测试未覆盖实体机键盘和系统浏览器差异。

## 发布限制

- 当前面向本地单进程演示与开发。重启会清空会话、引用和幂等缓存。已启用的长期个人档案保留。多实例、远程暴露、TLS、账号生命周期和分布式会话仍待建设。
- 限制过滤依赖原始配料和有限知识，无法保证过敏安全。营养和医疗判断不在本阶段范围内。真实库仅支持知识库中有证据的替换。
- 本阶段没有公开下厨房原文、私有语料、模型权重或独立留出成绩。若模型与检索环境不齐，可独立复现默认演示、浏览器验收与已提交报告的统计。
