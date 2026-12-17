# 知味厨房 · Agentic Recipe

[![CI](https://github.com/HenryMYC/Agentic-Recipe/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/HenryMYC/Agentic-Recipe/actions/workflows/ci.yml)
[快速开始](#快速开始)　[实验结果](#实验结果)　[四道失败题](docs/clarification-cases.md)　[架构与部署](docs/phase4.md)　[0.4.1 审查记录](docs/review-0.4.1.md)

一个能记住忌口、规划多道菜、按位置换菜和追问步骤的中文个人烹饪 Agent。用户临时补充“明天不吃葱”后，即使撤销换菜，系统也会按用餐日期重新核对原菜谱。每道推荐都能查到来源 ID、配料和步骤。

![知味厨房首页，可选择查菜谱、配菜单或换食材](docs/demo/phase4/home-1380.png)

[手机菜单](docs/demo/phase4/menu-390.png)　[回查原文](docs/demo/phase4/evidence-1380.png)　[工具执行轨迹](docs/demo/phase4/trace-390.png)　[七轮对话记录](docs/reports/phase4-demo.json)

## 快速开始

使用 Python 3.10+ 和带 FTS5 的 SQLite。默认使用 [24 道自写菜谱](src/agentic_recipe/recipe_agent_v3/recipe_agent/demo_recipes.json)与规则，支持离线运行。源码目录内只用标准库就能看五轮对话。

```bash
git clone https://github.com/HenryMYC/Agentic-Recipe.git
cd Agentic-Recipe
python src/agentic_recipe/recipe_agent_v3/main.py --demo
```

要打开网页，在仓库根目录执行以下命令。Windows PowerShell 可用 `.venv\Scripts\Activate.ps1` 激活环境。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[api]'
python -m uvicorn agentic_recipe.recipe_agent_v3.recipe_agent.api:app --host 127.0.0.1 --port 8000 --workers 1
```

打开 [本地页面](http://127.0.0.1:8000/)，在同一个新对话中依次输入下列四句话。点击「做法与原文」看证据，点击「执行轨迹」看调用和过滤。

| 输入 | 内置库的预期行为 |
| --- | --- |
| 明天番茄炒蛋怎么做 | 返回含葱的版本 `#105`，记录明天的用餐日期 |
| 换一个 | 换成不含葱的 `#106`，保留上一个版本 |
| 明天不吃葱 | 增加明天的限制 |
| 撤销 | 解释原菜含葱，保留 `#106`。撤销菜单不会撤销新忌口 |

## 一轮请求如何执行

```mermaid
flowchart LR
    U["Web / CLI / 评测"] --> H["Harness · 恢复任务与加载记忆"]
    H --> D["规则或受限 Qwen3 决策"]
    D --> S["搜索 / 规划 / 改做"]
    S --> T["检索与原文回查"]
    T --> V{"证据与约束校验"}
    V -->|通过| R["提交结果与引用"]
    V -->|缺信息或冲突| Q["追问或保留原菜单"]
    Q --> H
```

- [Harness](src/agentic_recipe/recipe_agent_v3/recipe_agent/harness.py) 管理待确认任务、工具预算和状态提交。个人档案按用户隔离，库存与菜单按会话保存。用户明确新增的限制独立于菜单提交。
- [三个 Skills](src/agentic_recipe/recipe_agent_v3/recipe_agent/skills/) 分别处理查菜、组合规划和有依据的食材替换。每个技能声明可调用的工具，改做建议单独展示变更步骤。
- [自适应检索](src/agentic_recipe/RAG/retrieval.py) 按查询选择菜名匹配、中文 FTS5 或 BGE-M3 与 FAISS。近似菜名需用户确认，提交前重新核对配料与步骤。
- [本地 Qwen3](docs/phase4.md) 可参与路由和合格候选选择。模型只能从程序给出的动作中选择，无法直接改写档案或编造步骤。默认关闭生成模型。

## 实验结果

**为什么默认采用规则？** 在 57,370 份下厨房代表菜谱上，0.4.1 重跑了 60 个开发任务、120 轮对话。任一轮失败，整题失败。开启模型后部分菜谱选择发生变化，任务通过数持平。

| 开发实验 | 对照结果 | 可核查材料 |
| --- | --- | --- |
| 完整 Agent，固定候选与实时检索 | 规则、0.6B、0.6B 加技能说明、4B 加技能说明均为 **56/60**。后两组路由冲突从 24/84 降至 2/84 | [逐题结果](docs/reports/release-0.4.1-agent.json)　[实验设计](docs/phase4.md#模型是否值得默认开启) |
| 检索，64 道查询 | 固定融合与自适应的 Hit@5 分别为 59/64、61/64。向量调用从 64 次降至 16 次 | [检索对照](docs/phase3.6.md#检索实验) |
| 菜单规划，120 个合成场景 | 119 个有解。按有限候选池的枚举最优值，Greedy 命中 88 个，宽度为 3 的 Beam 命中 114 个 | [三种算法](docs/phase3.md) |
| 个人记忆，50 个跨会话评测轮次 | 在自写菜谱与合成对话上，仅改变同一用户是否共享档案，回答通过数从 17 增至 50 | [记忆对照](docs/phase2.5.md#验收与对照实验) |

**四道失败都在首轮澄清。** 例如“肉末和茄子一起烧怎么做”排第一的是“肉末烧茄子”，严格标签要求“肉末茄子”。另有一题的标准菜名未进入前 80 项。保留原分数，分开追查候选召回、排序和标注边界。[逐题复盘](docs/clarification-cases.md)

各组分母不同，题目有重叠。以上是开发或回归结果，独立留出集尚未冻结。数据来自[下厨房公开镜像与抽样流程](docs/phase3.5.md)，与初版未上传的文件是否相同无法核实。仓库不随附原始语料、索引、个人档案或模型权重。

## 复现与扩展

```bash
python -m pip install -e '.[test]'
python -m pytest -q
recipe-eval --validate
recipe-eval --suite phase2 --gate strict --report outputs/phase2.json
python -m scripts.verify_integration
```

[GitHub Actions](.github/workflows/ci.yml) 在 Python 3.10 和 3.13 上执行 CPU 回归、候选回放和报告校验，另跑 Chrome 桌面与手机视口测试。报告校验使用已有实验记录，重新推理需要准备本地索引和权重。

| 想了解 | 入口 |
| --- | --- |
| 启用语料、个人档案、模型或 HTTP API | [命令行指南](docs/usage.md)　[部署与成本](docs/phase4.md) |
| 建设题单、检查失败和版本回归 | [评测工作区](evals/README.md)　[评测设计](docs/evaluation-design.md)　[标注规范](docs/annotation-guideline.md) |
| 追踪设计与选型 | [技术设计](docs/agent-design.md)　[菜谱实体与知识](docs/phase3.7.md)　[可靠性实验](docs/phase3.8.md)　[开发进度](docs/roadmap.md) |

当前适合本机单进程使用。会话与幂等缓存随服务重启清空，启用的 SQLite 个人档案会保留。忌口过滤依赖有限规则及菜谱记录，无法保证过敏安全。
