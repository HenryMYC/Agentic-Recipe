# 对话评测工作区

[真实库任务对照](../docs/phase3.6.md)支持 `recipe-eval --mode corpus --cases evals/datasets/experiments/agent36.json`。可追加 `--retriever adaptive`。`python scripts/ablate_corpus.py --verify-report docs/reports/phase3.6-agent.json` 在 CPU 上核对已提交的 11 组统计。

[下厨房检索对照](../docs/phase3.5.md)使用[独立开发题单](datasets/experiments/retrieval.json)。`python scripts/eval_corpus.py --verify-report docs/reports/phase3.5.json` 可离线核对统计。有本地语料索引时可加 `--rescore` 复核标签。该题单独立于 `recipe-eval --validate`。

[设计与计分](../docs/evaluation-design.md) · [标注规范](../docs/annotation-guideline.md) · [JSON Schema](../src/agentic_recipe/evals/schemas/case_schema.json) · [首次验收结果](../docs/phase1.5.md)

从仓库根目录安装 `python -m pip install -e '.[test]'`。已有环境如尚未安装 `jsonschema`，也需要更新一次。只运行评测可安装 `.[eval]`。默认不启用模型。

```bash
recipe-eval --validate
recipe-eval --suite fixed --baseline docs/examples/dialogue-baseline.json --report outputs/fixed.json
recipe-eval --suite fts --report outputs/fts.json
recipe-eval --suite phase2 --report outputs/phase2.json --markdown outputs/phase2.md
recipe-eval --suite phase2 --case-id T11 --report outputs/T11.json
recipe-eval --suite memory --report outputs/memory.json --record-candidates outputs/memory.candidates.json
recipe-eval --suite memory --replay-candidates outputs/memory.candidates.json --report outputs/memory-replay.json
python scripts/compare_memory.py
recipe-eval --suite dev --report outputs/dev.json --markdown outputs/dev.md
```

各命令可单独运行。严格验收有失败时退出码为 `1`，报告仍会写出。比如 T11 注入库中不存在的 ID，用它检查工具结果能否绕过菜单校验。

| 入口 | 内容 | 运行时机 |
| --- | --- | --- |
| [fixed](datasets/regression/dialogue.jsonl) | 12 段对话，固定候选隔离决策 | 每次 CI，全部通过 |
| [fts](datasets/regression/retrieval.jsonl) | 10 段对话，真实 SQLite FTS5 | 每次 CI，全部通过 |
| [phase2](datasets/regression/phase2/) | 63 个回归场景，含故障注入 | 每次 CI 全部通过，并脱离 SQLite 逐轮复现 |
| [memory](datasets/regression/memory.jsonl) | 75 个个人记忆场景，203 轮，按用户、会话和日期运行 | CI 全部通过，回放决策并核对[共享档案对照](../docs/phase2.5.md) |
| [dev](datasets/dev/tasks.jsonl) | 30 个开发样例，按做法、菜单、多轮各 10 个划分 | 本地诊断和调参，CI 仅检查数据 |
| [holdout](datasets/holdout/README.md) | 留出集登记和冻结要求 | 独立复核后用于发布实验 |
| [bad_cases](datasets/bad_cases/README.md) | 失败样本的脱敏、缩减和晋升流程 | 发现问题时 |

`--suite` 使用仓库相对路径。在其他目录使用 `--cases` 传入明确的题单路径。`schema`、固定候选和演示菜谱随 Python 包分发。题单和基线由仓库管理。原始数据和私有留出题不打进安装包。

## 技能回归与消融

```bash
python -m pytest -q tests/test_skills.py tests/test_skill_experiments.py
python scripts/compare_planners.py --repeat 5
```

技能的 30 个交互场景与脚本同目录管理，使用 pytest 检查组合路径和提案。规划对照包含 120 题。[模型输入](datasets/experiments/skills.json)另含 28 个决策请求。每套协议各跑四组，结果及本地模型复现步骤见[技能实验文档](../docs/phase3.md)。

## 重点看哪一轮

打开报告，按 `cases[].id` 找到场景。先读 `turns[].expected`，再看 `intent`、`events`、`state` 和 `result`，按 `issues[].stage` 与 `check` 定位失败。`planned_faults` 是本轮预定注入序列，实际消耗情况在 `events[].fault`。用 `--case-id` 可单独回放。

## 固定逐轮候选

```bash
recipe-eval --suite phase2 --report outputs/live.json --record-candidates outputs/candidates.json
recipe-eval --suite phase2 --report outputs/replay.json --replay-candidates outputs/candidates.json
```

`traces` 按场景 ID 存放脱敏执行记录。`lookup_ids` 只记录显式回查，`events` 只记录搜索。原始报告和录制文件应保存在本地。见[回放口径与限制](../docs/phase2.md)。

## 对比 Phase 1.5 已知失败

```bash
recipe-eval --suite phase2 --gate no-regressions --baseline evals/baselines/phase2.json \
  --report outputs/phase2-ci.json --markdown outputs/phase2-ci.md
```

`gate.passed` 回答本次是否达到门槛。`summary.passed_cases` 回答有多少整段任务真正通过。两个数字的含义不同。CI 不会自动更新[基线](baselines/)。
