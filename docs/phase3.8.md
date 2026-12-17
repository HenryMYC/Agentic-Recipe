# Phase 3.8 · 可靠性与泛化评测准备

[对照汇总](reports/phase3.8.json) · [60 题回放](reports/phase3.8-replay.json) · [知识库清单](reports/phase3.8-catalog.json) · [复核包摘要](reports/phase3.8-review.json)

本阶段从 `4d4322c` 开始。真实语料上的严格开发集维持 **56/60**。两道澄清题的正确候选从第二位升至首位。另一个独立的技能实验中，先检查候选是否可行，再决定是否调用模型，两种模型都少调用 9 次。尚未发布独立留出成绩。

## 1. 如何运行

按 [Phase 3.5](phase3.5.md) 建立语料库。已使用 3.7 知识库的环境请指定新目录，保留旧目录供回滚。加载时必须同时匹配规则版本、语料版本、知识库文件摘要及内置元数据。

```bash
# 新环境。若此路径已存在，指定其他 --out 并同步调整下列 --knowledge-dir 或 --knowledge
python -m agentic_recipe.knowledge.catalog --out outputs/knowledge
agentic-recipe --knowledge-dir outputs/knowledge --json -q '鸡蛋汤把葱花换成香菜'
agentic-recipe --knowledge-dir outputs/knowledge --json -q '我不吃香菜，鸡蛋汤把葱花换成香菜'
python scripts/knowledge_queue.py --output outputs/phase38/next-terms.json
```

第一条改做命中 #11289，引用保留原菜谱和修改步骤。第二条不能发布受限目标。HTTP 配置沿用 `RECIPE_KNOWLEDGE_DIR`。不配置知识库时不启用新替换或鱼种重排，随代码发布的忌口词表仍然生效。更新词表后必须重新构建知识库。

## 2. 从未识别配料到有证据的规则

使用同一份下厨房镜像筛出的 57,370 份菜谱。统计分母均为 478,045 行配料。

| 统计 | Phase 3.7 | Phase 3.8 |
| --- | ---: | ---: |
| 词表节点 | 244 | 358 |
| 归一化后整项命中 | 249,085（52.10%） | 275,667（57.67%） |
| 至少命中一个词 | 384,460（80.42%） | 424,787（88.86%） |
| 未命中的不同清洗词 | 30,239 | 22,282 |
| 可替换的不同来源 | 63 | 277 |
| 绑定到原始步骤的替换 | 91 | 305 |

整项命中和局部命中有重叠。识别率只衡量词表覆盖，无法说明过敏识别准确率。规则仍可能遗漏隐含成分、跨句否定、复合商品和制备过程中的接触。系统不提供过敏安全保证。

**维护流程**　[导出程序](../scripts/knowledge_queue.py)按出现次数降序、同频按词排序，带上每个词至多三处原菜谱 ID、配料位置与原文。当前前 100 个待处理词涉及 9,420 行。导出结果保留在本地，目标文件已存在时拒绝覆盖。复核者填写规范名、关系类型、决定与理由。明确同义、确定归属、可能来源和暂缓收录分别处理。维护者在 [constraints.py](../src/agentic_recipe/knowledge/constraints.py) 提交规则与反例，更新版本、重新建库，重跑开发集与原有回归。词频只用于排处理顺序，线上不会采信未复核文件。

本轮增加低粉、凤爪、芫荽等别名，小麦、酒类、坚果等上层类别，以及高汤、沙拉酱、面包糠等可能来源。例如“低粉”能沿低筋面粉和面粉找到小麦。“沙拉酱”在鸡蛋限制下返回 UNKNOWN。硬限制同时排除 UNKNOWN 和 REJECT。泛称“鸡”“鸭”仅在整项出现时按肉类处理，避免误把鸡蛋或鸭蛋当成肉。

### 替换角色与原文回查

[知识库实现](../src/agentic_recipe/knowledge/catalog.py)将四个凉拌调味方向与四个末步撒料方向分开。每条记录绑定原始配料、步骤、角色、来源摘要。新规则要求单一配料、只在最后一步出现一次、命中撒料动作且没有指定歧义线索。已含目标、替换原料是菜名的一部分、后续还有烹煮动作等情况不生成新撒料规则。

| 角色 | 方向 | 规则数 |
| --- | --- | ---: |
| 凉拌调味 | 香醋 → 米醋或陈醋，白醋 → 米醋，米醋 → 香醋 | 91 |
| 末步撒料 | 葱花 → 香菜 | 118 |
| 末步撒料 | 香菜 → 葱花 | 47 |
| 末步撒料 | 白芝麻 → 黑芝麻 | 42 |
| 末步撒料 | 黑芝麻 → 白芝麻 | 7 |

初次建库得到 306 条。#52527 在替换香菜后仍含无法判断成分的调味料。建库时现先用修改后的完整菜谱检查旧料限制，排除这条。在线继续执行过敏检查、目标限制检查、来源回读和完整补丁比对。集成测试对 305 条规则逐一从当前菜谱 ID 发起改做，核对原文未变，并在禁用目标时再次执行，均被拒绝。上述计数并不代表 305 个独立菜名，也未进行口味等价性验证。

### 有证据的鱼种和整鱼排序

只在语义检索中，针对识别出单一鱼种的请求，从原有前 20 名中优先展示有该鱼种配料证据的候选。要求整条时还需鱼身、去鳞等线索，鱼片、切块或去骨等线索优先。未找到更好证据则保持原顺序。规则是启发式，步骤里其他配料的切法也可能干扰判断。不会新增召回 ID 或绕过用户确认。

| 题号 | 旧首位 | 新首位 | 证据 |
| --- | --- | --- | --- |
| 020 | #10499 红烧鱼块 | #627 红烧带鱼 | 原首位用草鱼，用户明确要带鱼 |
| 023 | #10245 蒸鲈鱼 | #2543 清蒸鲈鱼 | 原首位取部分鱼肉，新首位有整鱼处理步骤 |

[题单](../evals/datasets/experiments/agent36.json)、[初始候选池](reports/phase3.7-pool.json)、[79 对分级草稿](../evals/datasets/experiments/relevance37.json)均保持原样。12 道澄清题的首位 ≥2 分从 10/12 到 12/12，nDCG@3 从 0.8887 到 0.9268。Hit@3 同为 12/12。两题原来的第二位已满足严格菜名要求，因此 60 题严格成绩没有提高。014、015、017、019 仍未命中原标签，详见[上阶段归因](phase3.7.md)。真实 BGE-M3 与 FAISS 运行得到同样的失败集合和候选顺序，共 84 次搜索、36 次 FTS、12 次向量调用。此处按已知错误改进，不能外推到未见问题。

## 3. 模型、提示和可行性检查

使用本地 MLX，Qwen3-0.6B 与 Qwen3-4B 均为 4bit，关闭思考。评审与技能决策分开测试，模型输出不用于写入知识库或自动裁决留出标签。

### 3.1 相关性判断

固定 79 对开发样本，按 [3.7 评审协议](phase3.7.md)比较四个数字 token 的下一词分数。两种提示只相差四条自写示例。复跑时只复用相邻请求完全相同的 token 前缀，截断前一条样本独有的缓存。0.6B 两组预测均复现历史记录。

| 模型与协议 | 与草稿同分 | 误放 / 32 | 误拒 / 47 | F1 | 二次加权 κ |
| --- | ---: | ---: | ---: | ---: | ---: |
| [0.6B 零样本](reports/phase3.7-judge.json) | 4/79 | 0 | 47 | 0 | 0 |
| [0.6B 四示例](reports/phase3.7-few.json) | 35/79 | 32 | 0 | 0.7460 | 0 |
| [4B 零样本](reports/phase3.8-4b-zero.json) | 42/79 | 20 | 2 | 0.8036 | 0.4690 |
| [4B 四示例](reports/phase3.8-4b-few.json) | 41/79 | 22 | 3 | 0.7788 | 0.4722 |

按 ≥2 分二分，切换示例后 0.6B 的 79 个判断全部翻转，4B 翻转 9 个。4B 已能区分部分候选，但零样本仍误放 20 个低分候选。草稿也缺少独立裁决，两种模型都不承担发布判分或忌口放行。

### 3.2 技能选择实验

使用 [28 道演示库题](../evals/datasets/experiments/skills.json)与 [bounded 协议](../scripts/ablate_skills.py)。规则路由后，模型从候选 ID 中选择，也可返回空数组。程序继续独立校验限制、数量和改做证据。四组分别运行 28 次，两种模型共 224 条记录。小模型在当前代码下重跑，与[原结果](reports/phase3-bounded.json)逐条核对，除时延外字段一致。参见 [4B 原始记录](reports/phase3.8-bounded.json)。

| 实验组 | 0.6B | 4B | 换到 4B 后新增通过 / 新增失败 |
| --- | ---: | ---: | ---: |
| A 基础工具说明 | 16/28 | 17/28 | 3 / 2 |
| B 全量技能说明 | 16/28 | 16/28 | 2 / 2 |
| C 按需技能说明 | 14/28 | 17/28 | 4 / 1 |
| D 按需说明与脚本建议 | 21/28 | 21/28 | 0 / 0 |

D 组有 7 个相同失败。5 个选择违反当前限制，2 个改做没有适用规则。验证器均能阻止错误发布，但模型没有按题意主动返回空结果。

### 3.3 为什么先查可行性

在分析上述失败后增加[第五组实验](../scripts/gate_experiment.py)。固定 D 组的路由、候选、提示和解码方式。当查询已解析且脚本返回空列表，当前候选池下没有可行建议，直接返回空数组。工具超时仍按异常处理。非空建议继续交给模型选择，并走同一套校验。这个开关仅用于演示库实验。真实语料的默认 Agent 没有切换为生成模型决策。

| 记录 | 通过 | 模型调用 | 无解题跳过模型 |
| --- | ---: | ---: | ---: |
| [0.6B 加检查](reports/phase3.8-gated-0.6b.json) | 28/28 | 15 次 | 9 题 |
| [4B 加检查](reports/phase3.8-gated-4b.json) | 28/28 | 15 次 | 9 题 |

每个模型原先调用 24 次，减少 37.5%。9 题中有 2 题原先已正确返回空结果，故净增加 7 题。4 道无需调用模型的其他请求不变。仅能说明这批已知开发题上的改善。检索漏召回也会造成候选为空，不能把当前池无解解释成全库无解。下一步应增加未见反例，专门统计误拒率。

## 4. 私有评测复核与冻结

[复核程序](../scripts/review_release.py)只查原始语料与评测材料，不运行 Agent。保留 Phase 3.6 草稿的原始 SHA-256。250 个任务共 320 轮，含 100 个做法、100 个菜单、50 个多轮任务。另有 79 对开发相关性标注，分开记账。两份复核表独立打乱，相关性问题隐藏已有分数、目标名和系统名次。任务复核要查看预期断言和可接受答案，不能称为全盲标注。

- 检查公开开发题、回归题、检索及技能问句，核对显式菜谱 ID、实体、配料组合、原文重复和索引视图。首问按归一化字符二元组 Dice 相似度 ≥0.8 排查，非完全相同且不足五个字符的短问跳过模糊匹配。
- 自动检查标出 31 个同组首问近似任务，记录相邻任务 ID。未发现当前检查所覆盖的公开实体或首问直接重叠。模板近似仍需人工判断。此方法无法排除全部语义改写或预训练污染。
- 当前缺少可核对的项目训练问句清单，`training` 为 null。两位独立复核人尚未填写。现有复核包仅供预审，不能冻结。仓库只提交汇总指纹，不提交原题、配料、步骤和身份信息。

### 操作步骤

```bash
# 本地已有私有草稿。以下命令默认生成预审包，不覆盖现有目录
python -m scripts.review_release prepare --bundle outputs/phase38/review-bundle

# 正式复核前传入实际使用的项目训练问句 JSONL，每行有一个非空 user 字段
BUNDLE=outputs/phase38/review-v1
TRAIN=outputs/private/training-queries.jsonl
python -m scripts.review_release prepare --bundle "$BUNDLE" --training "$TRAIN"
# 两位复核者分别填写 review-1.json 与 review-2.json
python -m scripts.review_release check --bundle "$BUNDLE" --training "$TRAIN"
# 有争议时由另一位裁决者填写生成的 arbitration.json
python -m scripts.review_release freeze --bundle "$BUNDLE" --training "$TRAIN" --release outputs/private/release-v1
python -m scripts.review_release verify --bundle "$BUNDLE" --training "$TRAIN" --release outputs/private/release-v1
```

表头填写 `reviewer` 和 ISO 日期 `date`。任务的 `decision` 填 `accept`、`revise` 或 `exclude`。相关性按[标注规范](annotation-guideline.md)填整数 0 至 3。每条都填写 `reason`。独立身份与清单完整性需由项目负责人核实，脚本只能校验填写内容、结构和摘要。替换题目后用 `--cases` 指向新的候选文件，重新审核，不覆盖旧稿。

`check` 输出一致性与分歧，标记项即便两人同意也要裁决。直接重叠、未通过项、未核查训练清单、重复身份、过期裁决或证据变更会阻止冻结。冻结成功后产生原题字节副本、裁决结果和版本清单，拒绝覆盖。`verify` 基于复核材料重新核对结果。普通 `recipe-eval --cases` 仍支持调试，不自动授予正式评测资格。

## 5. 复现与 CI

```bash
python -m pip install -e '.[test]'
python scripts/eval_knowledge.py --verify
python -m scripts.assess_reliability
python -m pytest -q

# 本地数据路径
RECIPE_TEST_CORPUS=outputs/xcf RECIPE_TEST_KNOWLEDGE=outputs/knowledge python -m pytest -q
python scripts/eval_knowledge.py --report outputs/phase38/replay.json
# 按 Phase 3.6 准备 BGE-M3 与 FAISS 环境
python scripts/eval_knowledge.py --live --device mps
```

公共 CI 仅重算公开实验的输入指纹、候选覆盖、配对输赢、评审指标和工具回放，不下载原始数据或权重。真实库测试另行运行。旧报告继续按 3.7 的版本指纹验证。

按 [Phase 3](phase3.md) 准备 MLX 环境和小模型，再获取大模型。两种模型的量化权重 SHA-256 记录在技能报告中。实验为单次贪心解码，性能数据与设备有关。

```bash
PY=outputs/phase3/llm/bin/python
"$PY" -c 'from huggingface_hub import snapshot_download; snapshot_download("mlx-community/Qwen3-4B-4bit",revision="4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25",local_dir="outputs/phase38/model",allow_patterns=["*.json","*.safetensors","merges.txt"])'
export PYTHONPATH=src:. HF_HUB_OFFLINE=1
for SIZE in 0 4; do
  MODEL=outputs/phase3/model
  if [ "$SIZE" = 4 ]; then MODEL=outputs/phase38/model; fi
  "$PY" scripts/judge_knowledge.py --reuse-prefix --model "$MODEL" --out "outputs/phase38/m$SIZE-zero.json"
  "$PY" scripts/judge_knowledge.py --reuse-prefix --few-shot --model "$MODEL" --out "outputs/phase38/m$SIZE-few.json"
  "$PY" scripts/ablate_skills.py --mode bounded --model "$MODEL" --report "outputs/phase38/bounded-$SIZE.json"
  "$PY" -m scripts.gate_experiment --model "$MODEL" --out "outputs/phase38/gate-$SIZE.json"
done
```
