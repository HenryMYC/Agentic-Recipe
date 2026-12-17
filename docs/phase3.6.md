# Phase 3.6 · 自适应检索与多轮任务评测

[检索明细](reports/phase3.6-routing.json) · [端到端明细](reports/phase3.6-agent.json) · [题单](../evals/datasets/experiments/agent36.json) · [待复核清单](reports/phase3.6-candidates.json)

## 从一次查询开始

在仓库根目录按 [Phase 3.5](phase3.5.md) 准备下厨房 SQLite、BGE-M3 与 FAISS。`adaptive` 不需要重排模型或生成模型。当前选项显式开启，默认 `corpus` 保留纯 CPU 的 `chinese`。向量模型在启动时加载，词法命中的请求能省去向量推理，仍有模型启动时间和常驻内存开销。缺失或错配的向量文件会报错。

```bash
python -m pip install -e '.[test,retrieval]'
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
if [ "$(uname)" = "Darwin" ]; then
  export DYLD_LIBRARY_PATH="$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("torch").origin).parent / "lib")')"
fi
agentic-recipe --mode corpus --retriever adaptive --json \
  -q '用可乐焖的鸡翅怎么做' -q '第一个' -q '第一道第一步是什么'
```

本机实测先列出可乐鸡翅、可乐鸡中翅、可乐鸡翅根。确认后才提交菜谱，追问第一步时引用同一 ID。HTTP 通过 `RECIPE_MODE=corpus RECIPE_RETRIEVER=adaptive` 开启，复用现有会话、用户隔离和请求幂等机制。macOS 两个 wheel 都附带 libomp 时，请在启动解释器前设置上面的运行库路径。

## 一次检索怎样决定是否调用模型

1. [检索器](../src/agentic_recipe/RAG/retrieval.py)先执行中文 FTS5。库存查询走 `inventory`，不使用模型。做法查询在前 80 个候选内比对规范化标准菜名与原始标题，有精确匹配就将它们稳定前置，记为 `exact`。
2. 缺少精确匹配时走 `semantic`，复用已经获得的词法结果，与 BGE-M3 向量结果按倒数排名加权融合。仅在前 20 个候选中再按 `2 × |Q ∩ D| / (|Q| + |D|) + 0.1 × 融合分` 排序。Q 和 D 是规范化查询与标准菜名的去重字符集合。此规则不调用交叉编码器，可能偏爱短菜名。
3. 近似结果与可提交结果分开保存。只有满足长度、描述性词语与标题重叠条件的查询才展示备选。搜索技能逐版本过滤忌口和过敏，再按菜名去重，最多展示三项。没有候选时返回无解，不把相似菜当成指定菜。
4. [Harness](../src/agentic_recipe/recipe_agent_v3/recipe_agent/harness.py)把待选 ID 和索引版本保存至 `pending_search`。纯编号回复触发版本核验、原库回查和当前限制复查。无效编号允许重选。取消、切换话题或切库后旧编号失效。待选菜不会写入已用 ID、菜单或改做来源。工具轨迹用 `route` 与 `suggestion_ids` 区分决策路径，后者记录过滤前的初选 ID，最终展示顺序保存在会话内。

## 检索实验

沿用 [64 道开发题](../evals/datasets/experiments/retrieval.json)和同一份 57,370 条代表菜谱索引。Hit@K 按菜谱 ID 排位，允许同名版本占不同位置。运行于 macOS arm64、MPS、Python 3.13.9，具体依赖与指纹见检索明细。三组先预热，再轮换执行顺序。延迟为单次本机观测。

| 方法 | Hit@1 / 64 | Hit@5 / 64 | Hit@10 / 64 | MRR@10 | 向量调用 | P95 毫秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 中文 FTS | 51 | 56 | 57 | 0.8233 | 0 | 38.0 |
| 固定融合 | 34 | 59 | 61 | 0.7094 | 64 | 59.5 |
| 自适应 | 56 | 61 | 61 | 0.9042 | 16 | 48.9 |

与固定融合相比，向量调用减少 75%。16 个改写查询的首位命中为 8 个，中文组为 4 个，固定融合为 3 个。自适应的改写查询 P95 为 78.5 毫秒，高于固定融合的 55.4 毫秒。减少调用不代表所有查询都更快。

## 真实库端到端对照

[脚本](../scripts/ablate_corpus.py)按任务隔离会话和个人库，走实际 Harness、搜索工具、技能、SQLite 回查和结果校验。使用确定性 Agent，未运行生成模型。每组 60 个任务、120 轮，任一轮断言失败即判整个任务失败。11 组共执行 660 个任务、1,320 轮。单组按题单固定顺序运行，P95 含工具和校验，不含模型加载。检索开发题与任务开发题有内容重叠，不合并计算总准确率。

| 配置 | 通过任务 / 60 | 通过轮次 / 120 | 向量调用 | 每轮 P95 毫秒 |
| --- | ---: | ---: | ---: | ---: |
| 自适应与默认库存规划 | 55 | 115 | 12 | 40.1 |
| 只换为中文检索 | 53 | 113 | 0 | 18.2 |
| 只换为固定融合 | 52 | 112 | 84 | 43.9 |
| 关闭菜名排序 | 52 | 112 | 12 | 38.1 |
| 关闭备选澄清 | 48 | 108 | 12 | 36.0 |
| 个人档案限会话 | 43 | 103 | 12 | 33.6 |
| 不保留待办 | 43 | 91 | 12 | 32.0 |
| 按过滤后的候选顺序取前 K | 55 | 115 | 12 | 31.5 |
| 贪心 | 54 | 114 | 12 | 31.0 |
| Beam | 54 | 114 | 12 | 34.9 |
| 有限穷举 | 54 | 114 | 12 | 32.7 |

**如何读对照。** 中文和固定融合实验组均开启与自适应相同的澄清入口，便于只对比排序。日常 `--retriever chinese` 和 `hybrid` 仍沿用严格菜名匹配。`no_resume` 只清除各类待办，保留用户库存、限制、工具预算及最终校验。`no_planner` 只在单进程实验中绕过菜单组合算法。结果不能外推为移除整个 Harness 或全部 Skills 的影响。

- **检索与澄清**。精确做法 12/12，改写澄清 7/12。后者首轮要求待选列表出现预标菜名且不提交菜单，第二轮给出明确菜名再查证据。编号确认另用集成测试验证。关闭轻量排序后少通过 3 个任务。开发期间使用这些题的失败现象调整过排序，保留全部失败题与原判据。
- **记忆与状态**。12 个跨会话任务均要求 A 的过敏限制持续有效，B 不受污染。关闭共享档案后这组全部失败。12 个恢复任务都要求先追问库存、恢复菜单、追问第二道第一步。关闭待办后这组全部失败。高差值与针对性选题有关。
- **规划**。24 个产出双菜菜单的任务中，默认规划的规范化缺料项合计 162，按原顺序取前 K 为 151，三种求解器各 102。按每份菜单内缺失配料去重，未计算克数和价格。三种求解器都在 `X36-D-menu-029` 漏掉了西兰花和虾仁共同覆盖要求。当前目标函数把覆盖作为加分项，有可能为了少买而舍弃一种库存。默认规划与顺序截取的任务通过数相同，尚未证明默认规划能提高任务成功率。
- **失败分析**。自适应组失败均为澄清名单未命中预标菜名。比如“肉末和茄子一起烧”只标了“肉末茄子”，近似做法可能被低估。正式评测应先独立审查可接受变体与问句歧义。使用词表检查忌口仍有漏判风险。

## 题单隔离与复跑

[候选题单审计](../scripts/audit_corpus_cases.py)仅检查数据和可行性，不调用 Agent。私有草稿含 100 个做法、100 个双菜菜单和 50 段多轮任务，共 320 轮、18 个模板组。130 个指定菜名任务检查来源 ID 和可用版本，120 个库存任务通过原库扫描验证至少存在两道不同且满足约束的菜。脚本比较公开对话、组号、明确目标 ID、上阶段标准名与多食材组合。它无法排除近似问法、未提供的训练数据泄漏或全部业务歧义。

本地 `evals/datasets/holdout/phase36-candidates.json` 由 Git 忽略，只提交摘要。来源标记为 synthetic，尚无独立复核人，没有运行留出集或发布正式得分。后续按[标注规范](annotation-guideline.md)完成近重复检查、争议裁决、签署和版本冻结。公开开发题保持独立文件，`recipe-eval --validate` 的旧 190 例分母不变。

```bash
# CPU 验证已提交报告，不需要原始菜谱
python -m pytest -q
python scripts/eval_corpus.py --verify-report docs/reports/phase3.6-routing.json
python scripts/ablate_corpus.py --verify-report docs/reports/phase3.6-agent.json

# 本地索引复核，最后一条还需要私有草稿
RECIPE_TEST_CORPUS=outputs/xcf python -m pytest -q
python scripts/eval_corpus.py --verify-report docs/reports/phase3.6-routing.json --rescore
python scripts/audit_corpus_cases.py

# 神经检索重跑
python scripts/eval_corpus.py --routing --report outputs/routing36.json
python scripts/ablate_corpus.py --report outputs/agent36.json
recipe-eval --mode corpus --retriever adaptive --cases evals/datasets/experiments/agent36.json \
  --case-id X36-D-dish-001 --report outputs/one36.json
```

去掉 `--case-id` 可跑全部开发题，严格模式有失败题时返回非零。详细日志可能包含原文，留在本地。CI 检查开发题结构、索引与报告指纹、分组汇总和小库状态机，不能替代真实模型复跑。
