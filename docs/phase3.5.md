# Phase 3.5 · 下厨房真实语料与检索对照

[题单](../evals/datasets/experiments/retrieval.json) · [逐题结果](reports/phase3.5.json) · [评测入口](../scripts/eval_corpus.py) · [测试](../tests/test_corpus.py)

## 先运行

在仓库根目录执行。CPU 版需要 Python 3.10+、SQLite FTS5、curl 和约 2 GB 的原始数据下载。完成本地构建后，问答可以离线运行。默认 `agentic-recipe --demo` 仍使用 24 道自写菜谱。

```bash
python -m pip install -e '.[test,api]'
python scripts/fetch_corpus.py corpus
python -m agentic_recipe.RAG.corpus --verify-mirror
agentic-recipe --mode corpus --json -q '推荐两道菜' -q '我有番茄和鸡蛋，不吃葱' -q '第二道菜第一步是什么'
agentic-recipe --mode corpus -q '我不吃葱，番茄炒蛋怎么做'
RECIPE_TEST_CORPUS=outputs/xcf python -m pytest tests/test_corpus.py -q
python scripts/eval_corpus.py --report outputs/lexical.json
```

下载脚本对已有文件复核长度和散列，断点文件后缀为 `.part`。构建器不会覆盖已有目录。若需重新构建，用 `--out outputs/new-index`，运行时配套指定 `--corpus-dir outputs/new-index`，向量与实验脚本用 `--root outputs/new-index`。自己的逐行 JSON 语料可通过 `--input` 导入，此时去掉 `--verify-mirror`。每行需包含字符串 `dish`、`name` 和非空字符串数组 `recipeIngredient`、`recipeInstructions`。

可选的神经检索再下载约 3.4 GB 权重与分词器。建议在独立虚拟环境安装，避免与 Phase 3 的 MLX 实验依赖冲突。以下命令按设备自动选择 CUDA、MPS 或 CPU。模型推理只读取本地目录。

```bash
python -m pip install -e '.[retrieval]'
python scripts/fetch_corpus.py bge-m3
python scripts/fetch_corpus.py bge-reranker-base
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
# macOS 下让两个 wheel 共用 PyTorch 的 OpenMP 运行库
if [ "$(uname)" = "Darwin" ]; then
  export DYLD_LIBRARY_PATH="$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("torch").origin).parent / "lib")')"
fi
python -m agentic_recipe.RAG.vectors --batch 128
agentic-recipe --mode corpus --retriever hybrid -q '可乐鸡翅怎么做'
python scripts/eval_corpus.py --neural --report outputs/retrieval.json
python scripts/eval_corpus.py --verify-report docs/reports/phase3.5.json --rescore
```

HTTP 与 CLI 共用运行时和 Harness。`/health` 返回检索方法、索引版本和设备。新语料与旧 `--mode full` 的向量编号不同，不能混用数据库和向量文件。

```bash
RECIPE_MODE=corpus RECIPE_CORPUS_DIR=outputs/xcf RECIPE_RETRIEVER=chinese \
python -m uvicorn agentic_recipe.recipe_agent_v3.recipe_agent.api:app --host 127.0.0.1 --port 8000 --workers 1
```

## 数据来源与取舍

初版没有随 Git 上传原始文件，无从核实旧副本的散列。本次从[下厨房数据集项目页](https://counterfactual-recipe-generation.github.io/dataset_en.html)追溯到公开语料，实际使用 [Hugging Face 镜像固定版本](https://huggingface.co/datasets/xzm1999/XiaChuFang_Recipe_Corpus/tree/413b15ea4e70e0cc9effb4b7ad65aaee646a4964)。所有数字均针对这个镜像。数据、模型和本地索引不随代码分发。[资源清单](../config/corpus-assets.json)固定仓库、版本、文件大小和校验值。

`data/recipe_corpus_full.json` 是逐行 JSON，大小 2,006,315,642 字节。SHA-256 为 `560df124ae6224c3b8a1a4ad4c45171faf73a3611d0b6059de14077d0d5bf552`。本机两次独立构建的 SQLite 内容指纹相同。

| 处理阶段 | 数量 | 口径 |
| --- | ---: | --- |
| 原始行 | 1,550,151 | 行号从 1 开始，作为该镜像中的 recipe_id |
| 缺少标准菜名 | 307,945 | 含 Unknown，避免误聚合 |
| 推广或联系方式命中 | 18,973 | 有限关键词与正则，可能漏检和误判 |
| 配料或步骤不完整 | 3,355 | 排除缺失、空项、错误类型 |
| 超出长度限制 | 304 | 限制配料、步骤和文本长度 |
| 同菜名重复 | 4,494 | 菜名、配料与步骤联合散列 |
| 有效去重记录 | 1,215,080 | 截断前数量 |
| 每道菜最多取两个版本 | 57,537 | 偏好标题含菜名、步骤完整、用料适中，平分时优先靠前行 |
| 清洗后存在空项 | 167 | 入库前剔除，不回填 |
| 最终入库 | **57,370** | **30,020** 个标准菜名，**114,740** 条检索视图 |

[构建器](../src/agentic_recipe/RAG/corpus.py)逐行读取，只保留去重散列和各菜名的限长堆，内存仍随唯一记录数增长。只写必要字段，不存作者字段。保留原配料和步骤作为证据，标准化文本仅用于匹配与规划。原文可能有噪声，不能视为已完成隐私清洗。每道菜限两个版本降低了向量成本，也会丢掉部分符合特定忌口的长尾做法。

## 检索与回查

- `raw` 用原始菜名或配料视图和 SQLite FTS5。`chinese` 先做 Unicode 规范化、别名映射和配料数量处理，再索引完整词串与相邻双字，按 BM25 排序。`whole` 是实验专用的内存 FTS5，对菜名、标题、配料和步骤用相同分词。原始视图与中文视图的分词、别名和匹配运算符一起改变，无法单独归因给某条规则。
- `dense` 将菜名和前六项配料编码为一条 BGE-M3 向量，最多 32 Token。CLS 转 float32 后做 L2 归一化。FAISS IndexIDMap2 包装 IndexFlatIP，使用稀疏的原始行号。SQLite 的做法和配料视图分别用 `10 × recipe_id + 1` 和 `10 × recipe_id + 2`。进入融合前统一到菜谱 ID。
- `hybrid` 对向量与中文检索各取前 80，分别按 0.65 和 0.35 加权计算倒数排名和。缺失通道贡献零。`rerank` 仅用 bge-reranker-base 对融合前 20 重新打分，输入为查询和同一菜谱短文本，最多 96 Token，尾部保持原序。
- 向量构建按文本长度和 ID 排序，保存 `vectors.npy` 和 `progress.json`。中断后以相同设备、批量、语料、模板及模型重跑。部署需保留 `rag.db`、`manifest.json`、`recipes.faiss` 和 `vectors.json`。加载时核对散列、维数、ID 集合、模板与模型指纹，错配会报错。
- Agent 查询指定菜时，额外要求规范化菜名或标题相符，防止相似菜冒充目标。搜索技能先按忌口过滤，再按菜名去重。菜单规划用规范化配料，证据显示原文。历史反馈按索引版本隔离。真实库缺少核验过的营养标签和逐条改做规则，健康检索和改做请求会明确返回无解。忌口检查是有限文本规则，可能漏掉隐含食材。

## 评测口径

64 道手写开发题分成四组，每组 16 道。检索器只看到原始查询与视图。精确菜名、别名、口语改写按预先列出的标准菜名集合判定，允许相同映射表下的别名。多食材要求每项都在至少一条原始配料中规范化子串命中。缺失目标保留在分母内。判定依赖别名表，食材子串可能误匹配，未做独立人工盲审。

每组方法用同一索引语料，按菜谱 ID 计位，同名版本可占多个位置。Hit@K 统计前 K 个候选至少有一个相关结果的题数。MRR@10 取首条相关结果排名倒数的均值，前十无命中记零。每种方法先预热一次，逐题轮换执行顺序，计时包括查询编码、召回与所需重排，排除加载、建库和标注。整篇检索使用内存数据库，延迟仅作参考。

## 2026-12-16 实测

macOS arm64，MPS，Python 3.13.9，SQLite 3.51.0，PyTorch 2.15.0，Transformers 4.57.6，faiss-cpu 1.16.1，NumPy 2.5.5，SentencePiece 0.2.3。向量维度 1,024，建库批量 128。单次计时会受缓存、输入长度和 MPS 编译开销影响。

| 方法 | Hit@1 / 64 | Hit@5 / 64 | Hit@10 / 64 | MRR@10 | 空返回 | P95 毫秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始 FTS | 36 | 37 | 38 | 0.5672 | 26 | 13.0 |
| 中文整篇 | 37 | 48 | 53 | 0.6569 | 0 | 7.5 |
| 中文分视图 | **51** | 56 | 57 | **0.8233** | 0 | 38.6 |
| BGE-M3 | 32 | 51 | **61** | 0.6402 | 0 | 218.5 |
| 融合 | 34 | **59** | **61** | 0.7094 | 0 | 67.5 |
| 融合加重排 | 27 | 53 | 58 | 0.5898 | 0 | 156.2 |

每格为首位命中数 / 前五命中数，分组各 16 题。

| 方法 | 精确菜名 | 别名 | 口语改写 | 多食材 |
| --- | ---: | ---: | ---: | ---: |
| 原始 FTS | 16 / 16 | 6 / 6 | 0 / 0 | 14 / 15 |
| 中文整篇 | 10 / 15 | 13 / 14 | 1 / 3 | 13 / 16 |
| 中文分视图 | 15 / 16 | 16 / 16 | 4 / 8 | 16 / 16 |
| BGE-M3 | 6 / 12 | 11 / 15 | 3 / 10 | 12 / 14 |
| 融合 | 7 / 15 | 12 / 16 | 3 / 12 | 12 / 16 |
| 融合加重排 | 2 / 14 | 8 / 14 | 3 / 9 | 14 / 16 |

**默认使用中文分视图。** 相比原始 FTS，首位命中多 15 题，空返回由 26 降至 0。零空返回仍可能意味着检索到了无关候选。融合在口语改写中前五命中多 4 题，适合继续研究候选扩展。重排让融合的前五命中从 59 降到 53，且 P95 增加约 89 毫秒，当前仅作为可选对照。

- `paraphrase-04` 问“糖和醋烧的排骨”，中文分视图前十没有命中。融合把目标排在第 4 位，重排又降到第 8 位。按菜名查询的严格保护仍可能拦住口语输入。
- `exact-01` 问“鱼香肉丝”，融合把“简易版鱼香肉丝”放在首位，标准名排第 2。题单严格按标准名评分，语义近似变体可能被低估。后续需要让独立标注者区分正确变体与错误菜名。

## 如何复核

CI 在自写小库上执行建库、检索、三种规划、证据校验、跨会话记忆和 HTTP 测试，另用 `python scripts/eval_corpus.py --verify-report docs/reports/phase3.5.json` 校验题单指纹、候选 ID 形状和分组统计。加 `--rescore` 需要相同本地 SQLite 库，会重新回查并判分。复核旧候选无法验证新版本排序是否变化，需要重新运行 `--neural`。CI 不下载模型或原始语料。

这组数值衡量候选排序。指定菜名保护、忌口、记忆与规划仍会改变最终回答。独立标注的留出集、真实用户成功率与完整生成模型链路尚待验证。
