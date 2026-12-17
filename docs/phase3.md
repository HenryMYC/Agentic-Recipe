# Phase 3 · 三个菜谱技能、菜单算法与模型实验

2026 年 12 月 16 日。`feat/recipe-skills` 从 Personal Memory 的 `e7210aa` 创建。当前可用 CLI、HTTP、SQLite FTS5 和本地模型实验脚本。三项核心技能已接入，完整向量索引和独立留出实验仍在[路线图](roadmap.md)中。

**选型结论**　用户明确要求少买时，在有上限的候选池中穷举，普通请求保留原来的库存优先顺序。备选 Beam Search 在 119 个有解样本中有 114 个达到同一目标的最优值。小模型在自由路由实验中频繁选错工具，线上接口继续使用可复现的规则优先路径。

## 五分钟复现

在仓库根目录启用 Python 3.10+ 虚拟环境。以下三条命令均不需要模型。

```bash
python -m pip install -e '.[test]'
agentic-recipe -q '马铃薯丝怎么做'
agentic-recipe --json --trace-file outputs/skills.jsonl \
  -q '今天有两个朋友来家里吃饭，冰箱里有鸡蛋、番茄、牛肉和土豆。我不吃辣，其中一个朋友不吃牛肉，帮我准备三道菜，尽量少买东西。'
agentic-recipe --json -q '把牛奶换成水' -q '香蕉燕麦粥'
```

1. 先查原词，未命中后用“土豆丝”检索，返回 `#108`。
2. 实测返回 `#106` 番茄炒蛋、`#104` 黄瓜炒蛋和 `#108` 土豆丝。缺少的食材包含调味品，默认没有免费调料。朋友的限制只在本会话保留。人数信息不用于估算克重。
3. 先澄清菜名，然后按 `#122` 原文提出改做建议。`adaptation.changed_steps` 为 `[1]`，原菜单不变。

对比三种算法可以固定同一请求。每条命令独立启动，避免已用菜谱状态干扰。

```bash
for method in greedy beam exact; do
  agentic-recipe --planner "$method" --json \
    -q '有燕麦、青菜、鸡胸肉和鸡蛋，我喜欢蒜，推荐四道菜，尽量少买'
done
```

HTTP 沿用[已有的身份和会话接口](phase2.5.md)。`POST /chat` 可传 `{"text":"有牛肉、洋葱和青椒，推荐两道菜","planner":"beam"}`。规划方式属于请求内容，复用同一个请求 ID 改算法返回 409。非法算法返回 422。`planning` 给出方法和可用的评分统计，`menu` 附每道菜的命中与缺料。`adaptation` 只在有依据的改做请求中出现非空值。CLI 和 API 每次调用均可指定算法，默认 `auto`。

## 运行边界与扩展方式

[技能注册表](../src/agentic_recipe/recipe_agent_v3/recipe_agent/skills/__init__.py)启动时只发现包内 `manifest.json`。元数据包含名称、版本、描述、路由意图、工具列表、依赖和输入输出说明。拒绝重复路由、缺失依赖和环。新技能需要增加包内资源、声明独立意图，并在入口接入对应的业务处理。

- 选中意图后才加载 `SKILL.md` 正文与 Python 脚本。普通路径执行脚本，指令说明用于技能上下文记录和模型实验。CPU 路径不要求模型解释 Markdown。模型实验的按需组只给当前任务加载对应说明及详细规则。
- 每轮记录 `trace.skills` 中的名称、版本、深度和指令字符数。`trace.plan` 记录方法、候选数和目标指标。字符数与实测模型 Token 分开统计。
- 父技能只能组合显式声明的子技能，默认最多两层。工具调用要通过当前技能的允许列表，并共享 Harness 的步数、重试与超时预算。这是内置代码的调用约束，不提供第三方脚本隔离环境。
- 用户反馈、查看记忆、取消、问候与已有菜单的步骤回查走已有流程。技能产生候选或修改提案。最终发布、状态提交、证据回查和硬约束复验仍由 [Harness](../src/agentic_recipe/recipe_agent_v3/recipe_agent/harness.py) 控制。

| 技能 | 实现与组合 | 失败行为 |
| --- | --- | --- |
| [recipe-search](../src/agentic_recipe/recipe_agent_v3/recipe_agent/skills/recipe-search/SKILL.md) | 菜名、库存或健康视图，按 ID 合并，过滤后按偏好排序，同名去重。菜名查询无命中时可按有限别名重试 | 区分无候选和被限制全部排除。换菜保留已用 ID 排除条件 |
| [meal-planning](../src/agentic_recipe/recipe_agent_v3/recipe_agent/skills/meal-planning/SKILL.md) | 组合搜索技能，保留指定位置，处理整组菜单、局部换菜和冲突确认 | 明确菜数不足时不提交部分菜单。单次最多四道 |
| [recipe-adaptation](../src/agentic_recipe/recipe_agent_v3/recipe_agent/skills/recipe-adaptation/SKILL.md) | 指定菜名时组合搜索技能，唯一当前菜可直接回查。输出来源 ID、删除项、增加项、修改后的配料与步骤、变更步骤编号 | 菜名不明确时追问。无规则、版本不匹配、原菜触发过敏限制或修改后仍冲突时不发建议 |

[改做规则与复验](../src/agentic_recipe/recipe_agent_v3/recipe_agent/adaptation.py)仅支持 `demo-v1` 的五类变更。蒜香拍黄瓜用姜替蒜、香蕉燕麦粥用水替牛奶、番茄炒蛋去葱、土豆焖鸡翅去葱、花生拌黄瓜去花生。每次对照原始菜谱、请求和变更规则重新计算差异。`evidence.kind=original_before_edit` 指向修改前的原文位置，不能把改写内容当成原库引文。改做建议独立于已提交菜单，后续位置追问仍指向原菜。词表和规则有限，无法提供过敏安全保证。

## Meal Planning 的三种算法

[规划代码](../src/agentic_recipe/recipe_agent_v3/recipe_agent/skills/meal-planning/scripts/run.py)先保留满足忌口与任务约束、确实使用库存、ID 和菜名均不重复的前 20 个候选。需要保留的菜与指定替换项作为固定项计入目标。穷举的最优性只针对该候选池。相同目标值按原候选下标顺序打破平局。

| 选择 | 每一步的决策 |
| --- | --- |
| `greedy` | 将已选组合扩展一道菜，保留当前最优的一组 |
| `beam` | 每次扩展后去除重复组合，保留最优的三组。宽度为一时与贪心等价 |
| `exact` | 遍历所需大小的所有组合，最多比较 C(20,4) = 4,845 组 |

普通优化目标为 `5 × 覆盖的库存种类 + 2 × 不同主料数 + 偏好分 − 2 × 缺料种类`。以配料表首项近似主料。偏好分累加每道菜的两倍口味净命中和最近一次正负反馈。缺料用整份菜单去重后的集合。经济模式首先最小化缺料种类，然后按上述分数排序。该目标没有价格、用量和营养约束。权重由开发者设定，未用用户数据训练。

`auto` 遇到“少买”“少采购”等表达选择经济模式的 `exact`。其他情况下沿用 Phase 2.5 的库存顺序启发式 `inventory`，以保持历史菜单与追问行为。它与实验中按组合得分排序的 `greedy` 是两种策略。

### 配对实验

[脚本](../scripts/compare_planners.py)使用固定种子 20261216 生成 120 个场景。每个场景抽取 3 至 10 种库存、请求 2 至 4 道菜，轮换限制与偏好。每题只检索一次，三个算法共享候选及次序，执行顺序轮换。均衡组 60 题都有解，经济组 60 题有 1 题无解，三种算法均返回空结果。下表仅统计有解题，最优命中按目标值判定，允许并列答案。

| 算法 | 均衡最优 | 均衡平均得分 | 经济最优 | 经济平均缺料种类 | 本机求解 P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy | 52/60 | 15.483 | 36/59 | 4.847 | 0.630 ms |
| Beam，宽度 3 | 59/60 | 15.750 | 55/59 | 4.542 | 0.747 ms |
| Exact | 60/60 | 15.817 | 59/59 | 4.492 | 2.907 ms |

每题每方法跑 5 次，共 595 次有解求解计时，不含检索和模型推理。计时受机器负载影响。CI 仅比较[确定性快照](reports/phase3-planners.json)。例如燕麦、青菜、鸡胸肉、鸡蛋四种库存，偏好蒜，要求四道菜且少采购时，贪心需要额外 8 种配料，Beam 和穷举均为 7 种。减少采购也会牺牲部分库存覆盖。

## Qwen3 消融实验

[题单](../evals/datasets/experiments/skills.json)含做法、菜单、改做各 8 题，以及 4 题无需工具的负样本。使用 [实验脚本](../scripts/ablate_skills.py) 和同一批本地 FTS5 菜谱。每题显式输入普通忌口，复用库存解析与校验，题目标签仅用于评分。这里测试模型选工具和选择候选 ID 的能力，不测自由生成整份菜谱。

| 组 | 模型能看见的附加信息 |
| --- | --- |
| A | 基本任务说明、工具候选 |
| B | A 加三个技能的全量流程和规则 |
| C | A 加当前任务对应技能的说明和规则 |
| D | C 加脚本给出的候选 ID 建议。模型仍可以拒绝或偏离建议 |

模型为 `mlx-community/Qwen3-0.6B-4bit`，修订 `73e3e38d981303bc594367cd910ea6eb48349da8`。在 Apple Silicon 本地用 MLX 推理，关闭思考模式，贪心解码，预热一次。每个协议、每道题、每组各运行一次并轮换顺序，共 448 条记录。包含探索阶段结果，协议调整后复用了题单，不能视为盲测。

| 协议与逐题数据 | A | B | C | D |
| --- | ---: | ---: | ---: | ---: |
| [自由输出](reports/phase3-free.json) | 1/28 | 0/28 | 0/28 | 0/28 |
| [模型路由加格式约束](reports/phase3-constrained.json) | 0/28 | 0/28 | 0/28 | 4/28 |
| [规则路由加格式约束](reports/phase3-fixed.json) | 9/28 | 4/28 | 4/28 | 19/28 |
| [规则路由加候选 ID 约束](reports/phase3-bounded.json) | 16/28 | 16/28 | 14/28 | 21/28 |

- 自由输出的路由最多生成 4 个 Token，选菜最多 30 个。模型经常解释答案或输出无效 ID。第二套协议增加四个示例、限制路由字母和三位数字数组。模型仍偏向 S，路由仅 8/28 正确。两个协议间同时改变了示例与格式，不能把差值全部归因于语法约束。
- 后两套协议共享现有意图规则。最后一套只允许从本轮原始候选中选取不重复 ID 或放弃。原始候选不足时只能返回空数组。掩码看不到正确答案，也不主动剔除忌口项。4 个负样本在这两套协议下由规则直接跳过，均计入分母。
- 首先要求路由正确。做法和改做检查期望来源 ID 或明确空结果。菜单检查数量、ID、重复菜、约束、证据及已标注的缺料上限。非法输出即使被拦截也计失败。脚本校验每次选中的改做来源，不把模型文本写进原菜谱。
- 最后一组协议中 D 的 7 个失败分为 5 次约束拦截与 2 次不支持的替换。脚本给出空建议时模型仍可能选菜。因此日常路径保留强制校验，未将小模型设为最终裁判。

| 候选 ID 约束下 | 平均输入 Token | 平均工具次数 | P95 整题耗时 | 约束拦截次数 |
| --- | ---: | ---: | ---: | ---: |
| A | 126.39 | 1.96 | 188.22 ms | 8 |
| B | 512.11 | 1.96 | 381.30 ms | 8 |
| C | 254.96 | 1.86 | 254.10 ms | 8 |
| D | 261.96 | 2.68 | 257.65 ms | 5 |

C 相比 B 平均输入减少约 50.2%，答对数少 2 题。D 相比 C 多答对 7 题，也增加了工具调用。耗时包括模型、检索与校验，排除模型加载。单次小样本没有显著性保证。

## 复核与复跑

```bash
python -m pytest -q
python scripts/compare_planners.py --repeat 5
diff -u docs/reports/phase3-planners.json outputs/planners-snapshot.json
python -m pytest -q tests/test_skills.py tests/test_skill_experiments.py
```

三个技能目录各存 10 个公共接口用例，由 [测试入口](../tests/test_skills.py)执行，独立于 `recipe-eval --validate` 的原 190 个场景。另测只加载命中技能、递归与工具权限、锁定项、独立枚举、伪造步骤、服务幂等和失败回滚。[模型结果复核](../tests/test_skill_experiments.py)重放已记录的路由与 ID，重新执行检索、约束检查和计分，并核对输入指纹。CI 不重跑模型，也不能复原推理耗时。

重新生成模型报告需要可用的 Apple Silicon GPU、独立推理环境和本地权重。以下命令从仓库根目录执行，避免和 `.[full]` 的 Transformers 版本冲突。权重及虚拟环境不随代码分发。

```bash
python3.13 -m venv outputs/phase3/llm
PY=outputs/phase3/llm/bin/python
"$PY" -m pip install mlx==0.32.5 mlx-lm==0.32.2 transformers==5.27.1
"$PY" -c 'from huggingface_hub import snapshot_download; snapshot_download("mlx-community/Qwen3-0.6B-4bit", revision="73e3e38d981303bc594367cd910ea6eb48349da8",local_dir="outputs/phase3/model")'
for mode in free constrained fixed bounded; do
  HF_HUB_OFFLINE=1 PYTHONPATH=src "$PY" scripts/ablate_skills.py \
    --mode "$mode" --model outputs/phase3/model --report "outputs/phase3/$mode.json"
done
```

开发使用 24 道自写菜谱和合成输入。扩展到真实用户前应独立标注自然语言任务、验证大规模召回排序、增加改做规则的专家复核。不得将本页指标外推为真实用户满意度或过敏安全保证。
