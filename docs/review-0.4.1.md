# 0.4.1 代码审查与版本整合

从主分支的 [Phase 2 基线](https://github.com/HenryMYC/Agentic-Recipe/commit/efe861d) 到 [Phase 4](https://github.com/HenryMYC/Agentic-Recipe/commit/a55f15e) 共 18 个线性提交。整合分支 `release/0.4.1` 从 `feat/agent-product` 建立，沿用个人记忆、三个技能、检索、知识、可靠性和产品交付的原始历史。保留各功能分支，采用 PR 合并提交。包元数据与 OpenAPI 使用同一个 [版本常量](../src/agentic_recipe/__init__.py)。

**结论**　修复了日期和约束丢失、指定换菜失败、重试时的账号边界及评测配置误用。新增 17 个 pytest 用例，原始开发集、标签和评分协议保持不变。重跑完整 Agent 对照，严格通过数仍为 56/60。[四道失败的候选与归因](clarification-cases.md)留作后续迭代的基线。

## 风险与处理

P1 表示可能返回违反已知限制的结果、混用账号或损坏持久化文件。P2 表示影响操作恢复、结果解释或复现。各行均列出验证入口。

| 优先级 | 复现与原因 | 修复与验证 |
| --- | --- | --- |
| P1 | “明天番茄炒蛋怎么做 → 换一个 → 明天不吃葱 → 撤销”。原逻辑按请求当天核对，恢复了含葱的 `#105` | 恢复前读取快照用餐日期，按新档案检查。冲突时保留 `#106` 和撤销栈。跨过有效期后不会复活已过期限制。[跨年与追问测试](../tests/test_memory.py) |
| P1 | 今天询问明天的菜，另一会话补充明天的忌口，原会话按编号确认时丢失目标日期 | 待办携带日期，编号越界重选与快照恢复后按当前档案回查。菜单追问与改做复用对应目标日期。[跨会话确认](../tests/test_adaptive.py) |
| P1 | “我不吃花生，鸡蛋”被拆成两句，鸡蛋被遗漏，还可能被误收为库存 | 显式限制中的已知食材清单先合并，保留新请求和同行者边界。档案表单明确处理多项和单项操作。[清单测试](../tests/test_memory.py) |
| P1 | 令牌失效后旧请求留在页面，重新连接可能把旧输入重发到新账号 | 凭据验证成功后再启用，关闭面板清除输入。401 结束旧对话，网络中断保留原请求 ID 重试。[浏览器测试](../scripts/check_web.py) |
| P1 | 将 HTTP 跟踪文件和 SQLite 记忆库指向同一文件，可能向数据库追加 JSONL | 启动前核对解析后的路径及现有文件身份，覆盖同路径、软链接、硬链接。CLI 也检查会话和日志。[启动测试](../tests/test_http.py) |
| P2 | 库存黄瓜、土豆，要求“第二道换成西红柿炒鸡蛋”。搜索能命中，最后一步只看字面菜名 | 在过滤后的候选内识别已登记的别名，真实库使用版本匹配的知识目录。增加有鸡蛋限制的反例。[指定换菜](../tests/test_clarification.py) |
| P2 | 选择编号时原库读超时后无法重新选择 | 仅在超时、暂时不可用或繁忙时保留待选上下文。过期索引和非法来源仍会失效。[故障注入](../tests/test_adaptive.py) |
| P2 | 在固定候选与回放路径指定 MLX，未执行的模型可能被误当成实验配置 | 发现矛盾配置直接失败，包括环境变量。独立 `--demo` 也拒绝外部模型。模型实验可用交互、`-q` 或配对脚本。[评测参数](../tests/test_eval_cli.py) |
| P2 | 旧报告绑定当时代码，新代码改动会使旧报告失去可校验性 | 保留原报告 SHA-256 与题单校验。新报告记录 63 个输入文件指纹，按任务逐项对比，再单独核对发布版本。[整合校验](../scripts/verify_integration.py) |

## 审查范围与边界

| 范围 | 已检查的行为 | 仍然存在的风险 |
| --- | --- | --- |
| [执行入口](../src/agentic_recipe/recipe_agent_v3/recipe_agent/harness.py) 与 [记忆](phase2.5.md) | 澄清、恢复、换菜、撤销、冲突、跨日、过期、用户隔离、并发写冲突与失败后的状态 | 自然语言解析仍依赖词表与规则。未知清单、否定和复合配料需要复核，不能保证过敏安全 |
| [检索与知识](phase3.7.md) | 索引与知识版本、原文回查、候选过滤、近似菜确认、改做来源、有限池菜单规划 | 简化标题可能隐藏主料。近似名称存在多个合理答案。未把草稿标注升格为正式成绩 |
| [模型与工具](phase4.md) | 有限动作、ID 资格、预算、失败降级、模型进程重启、输出证据和追踪 | 对含混意图的相对收益仍需新样本验证。不能从小型开发集估算线上准确率 |
| [API 与前端](../src/agentic_recipe/recipe_agent_v3/recipe_agent/api.py) | 会话锁、请求去重、陈旧引用、账号变更、桌面与手机视口、安装包静态资源 | 仅本机单进程。重启会丢失会话和去重缓存。SQLite 档案为明文。手机测试使用浏览器模拟 |
| [工程与评测](../.github/workflows/ci.yml) | Python 源码和脚本编译、静态检查、安装包、数据划分、快照、候选回放、历史指标与当前实现、原始语料排除 | 旧版训练和建库脚本仍有机器专用路径。本轮未重新训练 SFT、GRPO，未验证多机部署或公网安全 |

## 可复查的结果

- 0.4.1 在 Python 3.13 的隔离安装环境运行公开测试，399 通过、2 跳过。指定同版本下厨房索引与知识目录后 405 通过。真实库测试按条件参数化，所以两次收集数不同。
- 执行 [CI](../.github/workflows/ci.yml) 的固定候选、SQLite FTS5、Phase 2、个人记忆、故障回放、规划对照和报告核验。Chrome 通过 1380 × 890、390 × 844 两种视口以及个人账号流程。CLI 与 HTTP 比较 7 轮对话、1 次相同请求重放与 8 条引用。
- [原始实验](reports/phase4-agent.json) 和 [0.4.1 复测](reports/release-0.4.1-agent.json) 使用相同索引、知识、向量、模型权重、候选池和 60 题。R、C、D、E 各跑固定候选与实时检索，共 480 条成对任务记录。逐条核对首轮召回、建议、动作、状态、最终菜单 ID 与成败。改做另核对每组 12 个样本。耗时受机器负载影响，未用于判断两个版本是否等价。
- 4B 与带技能说明的 0.6B 分别有 2/84、24/84 次路由冲突，整题均为 56/60。四道未过题均只失败于首轮建议，第二轮由脚本重述菜名，并未证明用户愿意接受第一轮的近似菜。A、B 只在 24 道共用任务上报告，详见[分组及格式诊断](phase4.md#模型是否值得默认开启)。
- [原性能基线](phase4.md#性能与成本)仍属于 0.4.0。CI 重新计算存档指标和对照关系，重跑模型需要本地数据与权重。

## 本地复现

在仓库根目录使用干净虚拟环境。安装后执行以下命令，无需模型或私有数据。

```bash
python -m pip install -e '.[test]'
python -m pytest -q
python scripts/eval_product.py --verify
python -m scripts.verify_integration
python scripts/replay_product.py
```

准备好[本地语料、知识索引与模型](phase4.md#评测和压测)后，按用途切换到检索与 MLX 实验环境。写入新目录，保留发布快照。

```bash
RECIPE_TEST_CORPUS=outputs/xcf RECIPE_TEST_KNOWLEDGE=outputs/knowledge python -m pytest -q
python -m scripts.check_clarifications --corpus outputs/xcf
python scripts/eval_product.py --out outputs/recheck.json
python scripts/eval_product.py --verify --out outputs/recheck.json
python -m scripts.check_clarifications --report outputs/recheck.json --corpus outputs/xcf
```

**下一次评测**　优先补充标题简化丢主料的反例、同名不同做法的对照问句及明确拒绝变体的样例。分开记录候选池召回、前三项命中、用户确认后的证据和错误推荐。复核训练问句重叠、完成双人标注与裁决后，再冻结留出集。
