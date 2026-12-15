# Phase 1.5 · 评测体系验收记录

2026 年 12 月 14 日，基于 Phase 1 提交 `8066a5f`。 [运行命令](../evals/README.md) · [评测设计](evaluation-design.md) · [标注规范](annotation-guideline.md)

**原有 22 个场景全部通过。** 新增 63 个 Phase 2 验收场景，首次通过 45 个，暴露 18 个待修场景。另有 30 个开发样例。它们都使用规则和小型菜谱库，或固定候选。本次只度量可复现行为，不据此估计真实用户成功率。

| 题单 | 通过场景 | 通过轮次 | 解释 |
| --- | ---: | ---: | --- |
| [固定候选](../evals/datasets/regression/dialogue.jsonl) | 12 / 12 | 17 / 17 | 改动前 `47ff1e9` 为 6 / 12，逐轮复核仍一致 |
| [真实 FTS](../evals/datasets/regression/retrieval.jsonl) | 10 / 10 | 17 / 17 | 13 次实际 FTS 查询 |
| [Phase 2 候选回归](../evals/baselines/phase2.json) | 45 / 63 | 101 / 121 | 严格验收尚未通过，记录 20 个失败轮次、71 条失败断言 |
| [开发集](../evals/baselines/dev.json) | 21 / 30 | 32 / 42 | 做法 7 / 10，菜单 8 / 10，多轮 6 / 10。仅供诊断 |

## 下一步修复顺序

| 顺序 | 场景 | 观察与验收标准 |
| --- | --- | --- |
| 1 | [T11](../evals/datasets/regression/phase2/tools.jsonl) | 模拟检索工具将菜谱 ID 改为 `999999999`，系统照常推荐并写入最近菜单和已用 ID。需要在提交前查原库，拒绝未知 ID，两个状态字段都保持空 |
| 2 | T06、T07、T08、T09、T13、T15 | 超时或服务不可用时首个异常直接逃逸。单次故障后应恢复，连续故障应在预算耗尽后停止。T13 还要求保留上次成功菜单和新忌口 |
| 3 | T10、T14 | 工具缺字段触发 `KeyError`。应拦截结构错误，给出用户能理解的说明，允许下一轮继续检索 |
| 4 | [I10](../evals/datasets/regression/phase2/intent.jsonl)、[S08、S09、S20](../evals/datasets/regression/phase2/state.jsonl)、[E07](../evals/datasets/regression/phase2/e2e.jsonl) | “2个鸡蛋”被整体记为食材，“我还有香蕉”未提取。需要拆分数量、支持追加和移除库存、撤销单项限制、撤销换菜 |
| 5 | E02、E03、E04、E05 | 指定位置换菜会被当成普通信息或整轮换菜。要保留合规位置，发现新限制与锁定菜冲突时澄清，再按当前真实 ID 回查步骤 |

这是按风险列出的排查顺序。实现时可按 D4–D7 的依赖关系推进。修复每组后重放单题，再检查整组和原有回归。

```bash
recipe-eval --suite phase2 --case-id T11 --report outputs/T11.json
recipe-eval --suite phase2 --report outputs/phase2.json --markdown outputs/phase2.md
```

在 Phase 1.5 提交 `d5daf65` 上两条命令均返回 `1`。[Phase 2](phase2.md) 修复后均返回 `0`。查看 T11 的 `events[0].fault`、`state.last_recipe_ids`、`state.used_recipe_ids` 与 `issues`。只捕获异常，或只从最终文本中隐藏非法 ID，都不能满足验收。

## 本轮交付与验证

- 题单使用 v1 JSONL。保留 Phase 1 历史题单和报告，原始回答、状态和检索调用次数与迁移前一致。D06、D08 明确要求解释无解，D07 必须实际返回符合条件的菜谱。
- Phase 2 首测按类别分别为意图 14 / 15、状态 17 / 20、工具 6 / 15、端到端 8 / 13。P0 仍有 11 个场景未通过。新增场景和开发集属于构造样例，尚未经过独立人工复核。
- 在 macOS 的 Python 3.13.9、SQLite 3.51.0 环境中，从干净副本安装并在源码目录外运行 CPU 演示。校验 115 个场景，运行 pytest、基线复核、两个严格回归集及 Phase 2 退化检查。两份严格评测快照均可逐字节复现。[GitHub Actions 的 Ubuntu 双版本运行](https://github.com/HenryMYC/Agentic-Recipe/actions/runs/49313342329)已通过。
- 工程测试检查评分器能否识别错误，包含故意提供错误回答的反例。工程测试通过允许业务报告保留真实失败。
- S14–S17 通过回放器隔离会话和恢复状态，尚未验证服务进程重启、HTTP 请求幂等或并发隔离。T06–T15 中的故障由测试工具注入，没有向外部服务发送请求。未进行真实模型实验或训练。
- 待开发的 15 个 Skills 场景及 250 个独立留出任务均未计入。本地 [holdout](../evals/datasets/holdout/README.md) 和 [bad_cases](../evals/datasets/bad_cases/README.md) 目录只提交管理规范，原始私有数据默认被忽略。
