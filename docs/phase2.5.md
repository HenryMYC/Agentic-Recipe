# Phase 2.5 · Personal Memory

2026 年 12 月 16 日。先在 Phase 2 修复[澄清任务恢复](phase2.md)，通过[功能分支 CI](https://github.com/HenryMYC/Agentic-Recipe/actions/runs/49587071756)后合并。确认 [main CI](https://github.com/HenryMYC/Agentic-Recipe/actions/runs/49587315362) 通过后，从 [efe861d](https://github.com/HenryMYC/Agentic-Recipe/commit/efe861d) 创建 `feat/personal-memory`。

本阶段回答两个问题。换一个会话，系统还能按同一人的要求选菜吗？用户改变主意时，系统能否只修改相应范围内的记录，并保留其他限制？

## 用三个进程检查跨会话行为

在仓库根目录使用 Python 3.10+ 和启用 FTS5 的 SQLite。请用空的演示库复现。命令未指定 `--session-file`，每行都会新建会话。

```bash
python -m pip install -e '.[api,test]'
agentic-recipe --memory-db outputs/demo.sqlite3 --user-id alice -q '我对花生过敏' -q '我喜欢蒜'
agentic-recipe --memory-db outputs/demo.sqlite3 --user-id alice -q '/memory' -q '我有黄瓜，推荐一道菜'
agentic-recipe --memory-db outputs/demo.sqlite3 --user-id bob -q '/memory' -q '我有黄瓜，推荐一道菜'
```

第二次启动时，Alice 看到两条记录和蒜香拍黄瓜 `#102`。Bob 的档案为空，相同请求返回花生拌黄瓜 `#101`。这是 24 道自写菜谱上的实测结果。默认匿名模式只保留会话内信息。CLI 的用户标识适合可信的本机环境，任何能访问数据库的人都可以指定该标识。

## 哪些信息会留下

| 层 | 输入或状态 | 范围和清理方式 |
| --- | --- | --- |
| 工作记忆 | 待换菜的位置、原追问、待确认的更正 | 绑定当前任务。切换任务或取消后旧确认失效 |
| 会话记忆 | 库存、人数、菜单、朋友的忌口、本餐例外 | “本餐”以同一会话为界。换餐请新建会话或重置 |
| 个人事实 | 本人明确表达的过敏、普通忌口、喜欢与不喜欢 | 显式启用后可跨会话。长期记录保留到更正或删除，日期记录到期清理 |
| 用餐反馈 | 明确接受或拒绝当前菜单中的某道菜 | 每个用户保留最近 50 条，含菜谱 ID、索引版本、日期和正负标记。只用同一索引中该菜最新的反馈 |

[存储层](../src/agentic_recipe/recipe_agent_v3/recipe_agent/memory_store.py) 用 SQLite 保存每个用户的当前档案和递增版本。事实字段包括食材、类别、范围、主体、来源、可选的开始日、失效日及上级类别。仅保存解析出的字段，个人表没有对话原文列。数据库实例标识与用户标识共同生成归属键，防止误加载其他用户或另一数据库的快照。缺少归属信息的旧快照只在原会话中沿用已有忌口。

`今天`、`今晚` 和 `明天` 按 UTC+8 自然日解析，失效日不包含在有效期内。每轮按实际日期清理旧记录，再按目标用餐日筛选。先问“明天帮我推荐一道菜”，收到追问后再说“我有番茄”，目标日仍为明天。提前规划不会删除今天的限制。本餐例外可以覆盖本人的普通当日忌口，其他会话继续遵守当日限制。设置明天的限制不改变今天的例外。暂不处理任意日期、时区切换和周期日程。

## 如何处理冲突和纠错

[决策逻辑](../src/agentic_recipe/recipe_agent_v3/recipe_agent/memory.py) 只接受明确的规则表达。菜名查询、冰箱库存、一次换菜均不构成长期口味证据。下表每行独立执行，箭头表示下一轮。

| 输入 | 预期行为 |
| --- | --- |
| 我对花生过敏 → 我没有忌口 / 我喜欢花生 / 今天可以吃花生 | 保留过敏限制。软偏好无法放宽过滤 |
| 我对花生过敏 → 现在可以吃花生了 | 进入澄清。只在同一会话紧接着收到 `确认更正花生过敏记录` 才删除这一项。日期或档案版本变化后须重新发起 |
| 我不吃蒜 → 现在可以吃大蒜了 | 按别名匹配并撤销对应的普通忌口 |
| 我不吃蒜 → 今天可以吃蒜 | 仅当日例外，明天恢复。再次明确要求不吃蒜会取消放行 |
| 我不吃海鲜 → 现在可以吃虾了 | 解释上级约束。回复 `确认本餐允许虾` 后只收窄本餐的海鲜限制。独立的过敏或同行者限制仍生效 |
| 我不吃蒜，现在可以吃蒜了 | 同轮矛盾先按限制处理并澄清，不静默覆盖 |
| 朋友不吃葱 | 仅影响本会话。同行者的限制不写入个人档案 |
| 喜欢这道菜 / 拒绝#101 | 单道菜可用指代。多道菜须给出当前菜单中的 ID。拒绝一道菜不会自动新增食材忌口 |

- `/memory` 或“查看我的记忆”返回当前记录及反馈条数。“忘记对蒜的偏好”只移除口味偏好。
- CLI 的 `/reset` 或 HTTP 的 `POST /reset` 只清空该会话及其待办。用户档案仍在。
- `/forget` 后下一轮发送 `确认清空个人记忆`，清空本人档案与反馈。“取消”可中止。清空会保留版本信息，既有会话文件、服务日志和备份需单独管理。该命令不提供物理擦除保证。

## 执行顺序与一致性

1. [Harness](../src/agentic_recipe/recipe_agent_v3/recipe_agent/harness.py) 复制会话，读取最新个人档案。先处理待确认任务，解析变更并合成本轮有效约束。旧档案上的本餐放行在版本变化后失效。
2. 用菜名、配料、步骤及有限别名检查约束。重新检查旧菜单，冲突时拦截追问或撤销。检索后先过滤，再按匹配到的喜欢数减去不喜欢数、菜谱反馈排序。同菜名保留可用版本，多菜选择保留食材覆盖逻辑。提交前按原始记录再次校验。
3. 工具失败时丢弃候选菜单，仍提交已明确的限制。发布前在 `BEGIN IMMEDIATE` 事务内比较版本，即使本轮只读也检查。其他进程已经更新档案时放弃本轮结果。HTTP 返回 409，CLI 报错退出。重新读取后用新请求执行。
4. `state_version` 统计会话轮次，`memory_version` 只随档案内容变化增加。`trace.memory` 记录动作、版本和是否有个性化信号。个人原文、用户标识和令牌不会出现在这个字段。完整评测报告含输入与状态，须按私有数据管理。

## HTTP 本机演示

默认服务沿用[匿名会话接口](phase2.md)。个人模式要求同时配置数据库和用户令牌映射。以下命令在同一终端启动本机服务，生成一次性演示令牌，最后停止该进程。

```bash
export RECIPE_MEMORY_DB=outputs/http-demo.sqlite3
export DEMO_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export RECIPE_USER_TOKENS="$(python -c 'import json,os; print(json.dumps({"demo": os.environ["DEMO_TOKEN"]}))')"
python -m uvicorn agentic_recipe.recipe_agent_v3.recipe_agent.api:app --host 127.0.0.1 --port 8000 --workers 1 &
demo_pid=$!
for i in {1..30}; do
  curl -fsS http://127.0.0.1:8000/health 2>/dev/null && break
  sleep 0.2
done
curl -fsS http://127.0.0.1:8000/chat -H "Authorization: Bearer $DEMO_TOKEN" -H 'Content-Type: application/json' \
  -d '{"session_id":"one","request_id":"w1","text":"我不吃葱"}'
curl -fsS http://127.0.0.1:8000/chat -H "Authorization: Bearer $DEMO_TOKEN" -H 'Content-Type: application/json' \
  -d '{"session_id":"two","request_id":"r1","text":"番茄炒蛋怎么做"}'
kill "$demo_pid"
unset DEMO_TOKEN RECIPE_USER_TOKENS RECIPE_MEMORY_DB
```

第二个请求应得到无葱版本 `#106`。服务按令牌确认用户，忽略正文里的 `user_id`。每个令牌须唯一，至少 24 个无空白 ASCII 字符。个人模式下 `/chat` 和 `/reset` 都要求认证，错误或缺失令牌返回 401。

服务用用户和会话 ID 共同隔离状态。每会话缓存最近 64 个有请求 ID 的响应。相同请求可幂等重试，日期、档案版本或有效限制变化时拒绝旧缓存并返回 409。重启会丢失会话和缓存，磁盘档案仍可读取。当前只有单进程内存会话、全局锁和静态令牌，数据库为明文文件。请使用受控目录和合成数据。生产部署还需要独立的身份管理、密钥管理、数据保护与并发验证。

## 验收与对照实验

[记忆回归集](../evals/datasets/regression/memory.jsonl) 包含写入、召回、更新、时效、隔离、误推断各 10 例，另有冲突 15 例。[验收快照](reports/phase2.5.json) 通过 75/75 例、203/203 轮。实际执行 FTS5 查询 76 次，候选回放时为 0。每次回放仍重新执行档案读写与决策。原有 115 个场景全部保留，其中 30 个仅作开发诊断。

[对照脚本](../scripts/compare_memory.py) 同一份代码、题单、日期、菜谱和排序规则跑两次。唯一变化是档案按“人和会话”或“人”分配。下表各行可以重叠，不能相加。可在[对照快照](reports/phase2.5-comparison.json)核对题单指纹、菜谱指纹与变化轮次。

| 指标 | 每会话独立 | 同一人共享 |
| --- | ---: | ---: |
| 跨会话回答通过 | 17/50 | 50/50 |
| 违反排除要求或无解时仍出菜 | 26/33 | 0/33 |
| 其他用户出现意外记录或忌口 | 0/6 | 0/6 |
| 跨日后有效忌口或当日记录不符 | 2/8 | 0/8 |

第一行只选同一人在其他会话已出现、且标注了期望菜谱 ID 或无解的轮次。评判返回状态和输出、证据等外部断言，忽略内部档案与会话状态断言。33 轮由失败变为通过，反向变化为 0。其余三行分别检查明确的排除或无解题、隔离组中第二人的档案、时效组中晚于首日的轮次。详见[评分设计](evaluation-design.md)。

```bash
recipe-eval --validate
recipe-eval --suite memory --report outputs/memory.json --markdown outputs/memory.md \
  --record-candidates outputs/memory.candidates.json
recipe-eval --suite memory --replay-candidates outputs/memory.candidates.json --report outputs/memory-replay.json
python scripts/compare_memory.py > outputs/memory-comparison.json
diff -u docs/reports/phase2.5-comparison.json outputs/memory-comparison.json
python -m pytest -q
```

[存储与交互测试](../tests/test_memory.py)和 [HTTP 测试](../tests/test_http.py)另查跨连接重读、旧快照、并发更新、重复请求、日期边界和确认失效。全新 Python 3.13.9 环境通过 185 项自动测试，旧版 Phase 2 和开发集快照逐字节一致。CPU 演示使用规则解析与有限词表，复杂句可能漏判或误写，忌口过滤不能提供过敏安全保证。合成回归集已参与开发，结果只说明这些场景中的行为。独立留出集、真实用户、完整模型与大规模索引尚未验证。
