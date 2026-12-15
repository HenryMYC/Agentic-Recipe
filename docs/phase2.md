# Phase 2 · 从用户请求到可回放的菜单

2026 年 12 月 14 日 · [原始验收记录](phase1.5.md) · [Harness 入口](../src/agentic_recipe/recipe_agent_v3/recipe_agent/harness.py) · [HTTP 服务](../src/agentic_recipe/recipe_agent_v3/recipe_agent/api.py) · [后续计划](roadmap.md)

**在相同的 24 道菜谱和 63 个回归场景上，整段通过数从 45 提升到 63，单轮从 101/121 提升到 121/121。** 输入、预期和演示库的 SHA-256 与 Phase 1.5 一致。变化涉及状态解析、工具执行、菜单操作和证据检查，不能把全部收益归给某一个模块。没有使用生成模型。

## 用三轮对话检查菜单指代

在仓库根目录用 Python 3.10+ 安装后运行。CPU 版只依赖标准库，`.[test]` 额外安装评测和 HTTP 测试依赖。

```bash
python -m pip install -e '.[test]'
agentic-recipe --json --trace-file outputs/turns.jsonl \
  -q '有黄瓜、番茄和鸡蛋，不吃花生，两个人吃，推荐两道菜' \
  -q '保留第一道，第二道换成番茄豆腐汤，也不要蒜' \
  -q '第二道第几步放盐？'
```

| 轮次 | 可核对的结果 | 如果实现有问题 |
| --- | --- | --- |
| 1 | 两人、两道菜。菜单顺序为黄瓜炒蛋 `#104`、番茄炒蛋 `#106` | 把人数或鸡蛋数量当成菜数 |
| 2 | 第一项仍为 `#104`，第二项换成 `#107`，保留花生限制并新增蒜限制 | 重新规划整份菜单，或遗漏新增限制 |
| 3 | 回查 `#107` 原文第 2 步，回答“煮软番茄，放入豆腐煮透，加盐调味。” | 沿用旧菜的步骤或重新按相似度选菜 |

[原设计](agent-design.md)第二轮只说“保留第一道，第二道换一个，也不要蒜”。此时实测替代菜为姜醋黄瓜 `#103`，第三轮明确说明原文未提及盐，`step_ids` 为空。也可以用 `#107 第几步放盐？` 直接指定当前菜单中的菜。若上次换菜未完成，按位置追问会先请求确认。

## 12 月 16 日补充验收 · 澄清后恢复任务

此前只保存了换菜未完成的标记。用户回答“一起换吧”时，系统无法定位待修改的位置。现在会话快照会保存问题类型、原请求、菜单 ID、索引版本和待替换位置。可以用下面的对话复现。

```bash
agentic-recipe -q '有黄瓜、番茄和鸡蛋，不吃花生，两个人吃，推荐两道菜' \
  -q '保留第一道，第二道换一个，我不吃鸡蛋了' -q '好的，一起换吧'
```

- 确认后重新检查忌口，按原位置保留指定目标，替换其余冲突菜。数量不足时不提交半份菜单。读取超时后可再次确认。
- 回答“取消”会清除待办并保留限制。切换任务后旧确认失效。快照恢复后如果索引版本或菜单 ID 不一致，要求重新指定。
- 追问“第几步放盐？”后回答“第二道”会沿用原问题。撤销遇到限制时明确拒绝恢复旧菜。
- [状态回归测试](../tests/test_clarification.py)与 [HTTP 测试](../tests/test_http.py)覆盖快照恢复、拒绝、超时、跨会话和重发。旧版测试中 9 个新增场景失败，修复后 10 个场景与 HTTP 幂等用例全部通过，共 162 项测试。

修复提交 [afa1a00](https://github.com/HenryMYC/Agentic-Recipe/commit/afa1a00) 通过[分支测试](https://github.com/HenryMYC/Agentic-Recipe/actions/runs/49587071756)，合并到 [efe861d](https://github.com/HenryMYC/Agentic-Recipe/commit/efe861d) 后 [main 双版本测试](https://github.com/HenryMYC/Agentic-Recipe/actions/runs/49587315362)通过。下文保留 Phase 2 当时的接口与首次验收数据。后续的用户令牌、`memory_version` 和旧缓存失效规则见 [Phase 2.5](phase2.5.md)。

## 一轮内哪些信息可以提交

1. [上下文解析](../src/agentic_recipe/recipe_agent_v3/recipe_agent/context.py)先提取食材增减、忌口增减和人数。只在用户明确点名单项时解除限制。模型路由上下文保留全部忌口、菜单 ID 和待办意图，最近 12 项库存和两段各 80 字的请求进入提示。校验始终读取完整状态。
2. [会话状态](../src/agentic_recipe/recipe_agent_v3/recipe_agent/state.py)先保留明确变更，再用副本规划。每个已处理的非退出请求使 `state_version` 增加 1，包括澄清、无解和已处理的工具错误。CLI 通过 `--session-file outputs/session.json` 原子替换快照，旧文件缺少版本号时从 0 开始。
3. [执行器](../src/agentic_recipe/recipe_agent_v3/recipe_agent/tools.py)注册 `search_recipes`、`get_recipe` 和 `validate_menu`。每轮最多 8 次调用，包含回查、重试和校验，为完整模式的 5 个查询改写预留空间。每次索引读取最多等待 5 秒，超时或连接中断最多再试 1 次。空结果、非法结构和未知 ID 不自动重试。工具错误降级为固定说明，不输出后端异常文本。当前没有自动重规划。
4. [菜单操作](../src/agentic_recipe/recipe_agent_v3/recipe_agent/menu.py)按位置替换，检查保留项、已用 ID 和菜名。只有通过来源、步骤、配料、去重与忌口校验的菜单才能更新最近菜单和已用 ID。失效项记录在 `invalid_recipe_ids`。撤销最多保留 5 次换菜快照，按当前限制重新校验，保留已用记录。切换索引后拒绝用旧位置直接追问。
5. 返回 `ok`、`clarify`、`no_solution`、`error` 之一。`menu` 仅包含本轮提交的菜单。`matched` 和 `missing` 表示原料在已有库存描述中的匹配情况，未声明的调料也会列在 `missing`。`evidence` 记录菜谱 ID、索引版本和从 1 开始的步骤序号。

**失败示例 T13**　第一轮选中 `#102`，第二轮要求换菜并新增“不吃姜”，搜索连续超时两次。结果为 `error`、`warnings=["timeout"]`，菜单和已用记录保持 `[102]`，忌口保留花生和姜。若新增限制与旧菜冲突，助手会标记失效项。用下面的命令可在 `cases[0].turns[1]` 和 `traces.T13[1]` 分别核对状态和执行记录。

```bash
recipe-eval --suite phase2 --case-id T13 --report outputs/T13.json
recipe-eval --suite phase2 --case-id T11 --report outputs/T11.json
```

## HTTP 与 CLI 共用一个入口

```bash
python -m pip install -e '.[api]'
python -m uvicorn agentic_recipe.recipe_agent_v3.recipe_agent.api:app --host 127.0.0.1 --port 8000 --workers 1
```

在另一个终端发起请求。重复执行第二个请求可核对 `trace_id` 和 `state_version` 保持不变。

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","text":"番茄炒蛋怎么做","request_id":"a","expected_version":0}'
curl -sS http://127.0.0.1:8000/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"demo","text":"换一个","request_id":"b","expected_version":1}'
curl -sS http://127.0.0.1:8000/reset -H 'Content-Type: application/json' -d '{"session_id":"demo"}'
```

- `POST /chat` 保留 `session_id`、`raw`、`rendered`，新增 `trace_id`、`state_version`、`status`、`menu`、`evidence`、`warnings`。省略会话 ID 时服务端生成，后续交互与重试需带回同一个 ID。CLI 的 `--json` 保留顶层 `dishes` 或 `reply`。
- 同一会话保留最近 64 个带 `request_id` 的响应，先查重复请求，再检查可选的 `expected_version`。同一键换内容、渲染选项或预期版本，以及新的请求携带旧版本时均返回 HTTP 409。重新执行一次已返回错误的业务请求需换新键。重置或退出会清空该会话。
- [自动测试](../tests/test_http.py)覆盖多会话交错、8 个并发重复请求、版本冲突、重置和 CLI 对照。另用本机 Uvicorn 实测两个会话分别得到 `#106` 与 `#105`，8 个并发换菜请求共享一个响应，版本从 1 变成 2。单进程内存会话、全局串行锁适合本地演示。重启后 HTTP 会话与幂等缓存清空，尚未接入鉴权、多进程共享存储或吞吐压测。

## Trace 和逐轮复现

CLI 的 `--trace-file` 追加 JSONL。HTTP 返回追踪 ID，应用日志在 INFO 级别记录摘要。摘要包含状态差异、工具名、尝试序号、耗时、候选 ID、过滤原因、证据位置、模型调用和 Token 计数。库存和忌口只记录增减数量。原始问题、模型原文和检索词不会进入摘要。**会话文件与完整评测报告含原文。** 录制文件含候选和演示库原文，应放在 Git 忽略的 `outputs/` 中。

```bash
recipe-eval --validate
python -m pytest -q
recipe-eval --suite phase2 --gate strict --report outputs/phase2.json \
  --record-candidates outputs/phase2.candidates.json --snapshot outputs/phase2.snapshot.json
recipe-eval --suite phase2 --replay-candidates outputs/phase2.candidates.json \
  --report outputs/replay.json
recipe-eval --suite dev --report outputs/dev.json --snapshot outputs/dev.snapshot.json
```

[录制器](../src/agentic_recipe/evals/replay.py)位于故障注入层与示例 SQLite 库之间。回放复用相同题单与故障序列，校验文件摘要、每轮检索参数与顺序、意图、状态、回答、证据、过滤结果和评分。任一轮偏离会报出轮次并退出。实际耗时和随机追踪 ID 不参与比较。可在录制与回放两条命令中同时加 `--case-id E02` 缩小范围。

| 测量范围 | Phase 1.5 | Phase 2 | 依据 |
| --- | ---: | ---: | --- |
| 意图 | 14/15 | 15/15 | I10 分离数量和食材 |
| 状态 | 17/20 | 20/20 | S08、S09、S20 精确撤销与快照恢复 |
| 工具 | 6/15 | 15/15 | T06–T11、T13–T15 单次恢复、失败停止、来源和结构检查 |
| 端到端 | 8/13 | 13/13 | E02–E05、E07 保留位置、追问、冲突与追加库存 |
| 回归合计 | [45/63](../evals/baselines/phase2.json) | [63/63](reports/phase2.json) | 消除 71 条失败断言，新增 0 条 |
| 开发集 | [21/30](../evals/baselines/dev.json) | [30/30](reports/phase2-dev.json) | 42 轮，仅供调试 |

回归中有 84 次搜索尝试，实际 FTS 69 次。固定候选重放同样执行 84 次搜索尝试，实际 FTS 为 0。显式按 ID 回查有独立的 `lookup_ids`，只用于核对保留菜和恢复菜的证据。校验器自己的读库操作不能为输出补造来源。搜索次数、召回断言仍只看搜索事件。

本机 macOS、Python 3.13.9、SQLite 3.51.0 的全新环境执行了工作流中的命令，151 项测试通过。原固定候选 12/12 和 FTS 10/10 全部通过，开发集与 Phase 2 快照逐字节一致。工作流对 Phase 2 改用严格门槛，并增加离线回放。远端 [Phase 1.5 的 CI](https://github.com/HenryMYC/Agentic-Recipe/actions/runs/49313342329) 对应 `d5daf65`。

## 数据复核与未测边界

- 已逐组核对 30 个开发样例的输入、状态和菜谱 ID。DEV01–10 涵盖做法与问法变体，DEV11–20 涵盖库存、别名、菜数与无解，DEV21–30 涵盖任务切换、撤销限制、换菜及追问。DEV12 的可接受集合为 `[108,109]`，DEV22 为 `[108,110,121]`，同为土豆菜单但限制不同。DEV28 追问的是换菜后的 `#106`。这些样例已用于开发，未经过第二位标注者独立复核。
- [留出集](../evals/datasets/holdout/README.md)当前没有可核对的样本。下一阶段按菜谱近重复组与问法模板分组，分别准备 100 个做法、100 个单轮菜单和 50 段多轮任务。番茄炒蛋的同名版本、黄瓜菜单的换菜模板等已见组合需做跨集合复查。暂不报告泛化成功率。
- 仓库默认路径缺少完整语料、Qwen3-0.6B、本地 BGE-M3 和 `rag_out` 下的数据库、FAISS 及元数据。实际结果只覆盖示例 FTS 和固定候选。外部索引版本当前根据文件大小和修改时间作变更提示，完整内容指纹留给真实索引构建阶段。
- 读取超时限制调用方等待时间。Python 线程无法强制终止正在执行的后端操作，当前通过串行读和有界队列限制占用。模型推理没有硬超时。关键词与别名覆盖有限，不能用本项目判断食物过敏安全。
