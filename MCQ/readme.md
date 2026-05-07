# 1.py 使用说明

## 脚本作用

`1.py` 用于把上游 `step6 refined_answer.json` 转成一个“证据选择”多选数据集。  
每个问题会生成若干候选片段（包含正确证据、干扰项、可选的反事实干扰项），并输出为新的 JSON 文件，供后续训练、评测或人工检查使用。

脚本的核心目标是：

- 从 `step6` 的答案推理结果中抽取 gold evidence
- 为每个问题构造固定数量的候选选项
- 给每个选项生成简短 `snippet`
- 标注该选项是否为问题证据
- 可选调用 LLM 做摘要、反事实构造、相关性判断、后续“为什么是/不是证据”四选一题生成
- 支持断点续跑与 `related_dramaqa_qa` 回填

## 依赖

脚本依赖以下 Python 包：

- `openai`
- `tqdm`

同时依赖仓库内模块：

- `question_generation.utils`
  - `call_llm`
  - `get_long_path`

脚本会把 `Path(__file__).resolve().parents[4]` 加入 `sys.path`，因此默认假设当前文件位于项目较深层目录中，并且向上第 5 层是仓库根目录。

## 输入

默认输入参数：

```text
question_generation\test_v4_qa\test_ans_by_related_l1_v4\res\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251028\step6_gather_refined_answer_followup\v2_refine\refined_answer.json
```

输入文件应为一个 JSON 数组，数组中的每个元素对应一个问题。脚本会重点使用其中的信息：

- `question_summary`
- `question_type`
- `file_name`
- `answer_for_question_selection_trace`

其中 `answer_for_question_selection_trace` 会被进一步展开为证据项，用来生成：

- 正确证据选项
- 候选干扰项
- `related_dramaqa_qa`
- 来源定位信息，如 `answer_key`、`reason_id`、`time_span`

## 输出

默认输出参数：

```text
question_generation\test_v4_qa\test_ans_by_related_l1_v4\res\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251028\step7_build_evidence_selection\v1\evidence_selection_mcq.json
```

输出 JSON 顶层结构如下：

```json
{
  "input_path": "...",
  "config": {},
  "stats": {},
  "items": []
}
```

其中：

- `config`：记录本次构建时使用的主要参数
- `stats`：记录问题总数、实际输出数量、跳过数量、使用的 gold evidence 数量
- `items`：每个问题对应一条多选样本

单个 `item` 主要包含：

- `question_index`
- `question_summary`
- `question_type`
- `source_file_name`
- `instruction`
- `options`
- `gold_option_ids`
- `meta`

单个 `option` 主要包含：

- `option_id`
- `snippet`
- `description`
- `related_caption`
- `related_dramaqa_qa`
- `is_question_evidence`
- `question_relevance_basis`
- `is_gold`
- `distractor_type`
- `sim_score`
- `why_evidence_mcq`
- `source`

其中：

- `gold_option_ids` 表示该题的正确选项 id 列表
- `distractor_type` 常见值包括 `gold`、`counterfactual_from_gold` 以及其他干扰项类型
- `why_evidence_mcq` 是围绕该选项构造的“为什么它是/不是证据”的附加四选一题

## 主要处理流程

脚本整体流程如下：

1. 解析命令行参数
2. 读取 `refined_answer.json`
3. 根据配置决定是否初始化 LLM client
4. 将输入中的证据展开为 `EvidenceItem`
5. 对每个问题生成候选选项
6. 周期性保存输出和 checkpoint
7. 结束后输出统计信息

每个问题的处理逻辑大致为：

1. 找到该问题的 gold evidence
2. 将 gold evidence 先转成正确选项
3. 从其他问题的证据池中挑选干扰项
4. 可选地基于 gold 生成反事实干扰项
5. 为每个选项生成 `why_evidence_mcq`
6. 去重、补齐、编号并写入结果

## 关键能力

### 1. 证据摘要

脚本会把原始 `description` 和 `related_caption` 压缩成简短 `snippet`：

- 默认使用规则法
- 指定 `--use_llm_summarize` 后可改为 LLM 摘要

### 2. 干扰项筛选

干扰项选择时会综合考虑：

- 文本 token 相似度
- 时间跨度冲突或邻近关系
- 启发式支持分数
- 可选的 LLM judge 分数

其目标是尽量保留“有一定迷惑性，但又不是正确证据”的候选。

### 3. 反事实选项

启用 `--use_llm_counterfactual` 时，会尝试基于正确证据构造反事实片段；未启用时使用规则扰动作为回退方案。

### 4. 断点续跑

脚本支持 checkpoint：

- `--resume`：从 checkpoint 或已有输出中恢复
- `--checkpoint_path`：自定义 checkpoint 文件位置
- `--autosave_every`：每处理多少个问题保存一次
- `--keep_checkpoint`：任务完成后保留 checkpoint

### 5. related_dramaqa_qa 回填

脚本内置了 `backfill_related_only()`，用于把已有输出中缺失的 `related_dramaqa_qa` 补回来。

相关参数：

- `--backfill_related_only`
- `--auto_backfill_before_regen`
- `--resume_rebuild_empty_related`

如果 `--resume` 且输出文件已存在，脚本会优先尝试自动回填；如果覆盖完整，可能直接跳过重新生成。

## 主要命令行参数

### 基础参数

- `--input_path`：输入的 `refined_answer.json`
- `--output_path`：输出的 step7 数据文件
- `--options_per_question`：每题总选项数，默认 `10`
- `--max_gold_keep`：每题最多保留多少条 gold evidence，默认 `6`
- `--max_counterfactual`：每题最多生成多少条反事实干扰项，默认 `1`
- `--snippet_max_chars`：单条片段最大字符数，默认 `86`
- `--seed`：随机种子

### LLM 相关

- `--use_llm_summarize`：使用 LLM 摘要证据
- `--use_llm_counterfactual`：使用 LLM 构造反事实干扰项
- `--use_llm_why_followup / --no-use_llm_why_followup`：是否生成基于 LLM 的 follow-up reason MCQ，默认开启
- `--llm_model`：默认 `gpt-5.3-chat-latest`
- `--api_key`：调用模型所需 API key
- `--base_url`：默认 `https://api.vectorengine.ai/v1`

### 干扰项过滤相关

- `--exclude_adjacent_seconds`：与 gold 时间重叠或足够接近的候选将被排除，默认 `120.0`
- `--min_support_score_for_distractor`：优先选择支持分数不低于该阈值的难负样本，默认 `0.18`
- `--max_support_score_for_distractor`：候选作为干扰项的上限阈值，默认 `0.35`
- `--enable_llm_judge`：启用 LLM 对候选相关性再打分
- `--llm_judge_model`：judge 模型名，为空时回退到 `--llm_model`
- `--llm_judge_top_k`：仅对启发式 top-k 候选做 LLM judge，默认 `30`

### 恢复与回填相关

- `--resume`
- `--checkpoint_path`
- `--autosave_every`
- `--processes`：多进程 worker 数，默认 `50`
- `--keep_checkpoint`
- `--resume_rebuild_empty_related / --no-resume_rebuild_empty_related`
- `--backfill_related_only`
- `--auto_backfill_before_regen / --no-auto_backfill_before_regen`

## 运行示例

### 1. 使用默认路径运行

```bash
python 1.py
```

### 2. 指定输入输出路径

```bash
python 1.py ^
  --input_path "path\to\refined_answer.json" ^
  --output_path "path\to\evidence_selection_mcq.json"
```

### 3. 启用 LLM 摘要与反事实构造

```bash
python 1.py ^
  --input_path "path\to\refined_answer.json" ^
  --output_path "path\to\evidence_selection_mcq.json" ^
  --use_llm_summarize ^
  --use_llm_counterfactual ^
  --api_key "YOUR_API_KEY"
```

### 4. 从 checkpoint 恢复

```bash
python 1.py --resume
```

### 5. 只做 `related_dramaqa_qa` 回填

```bash
python 1.py ^
  --input_path "path\to\refined_answer.json" ^
  --output_path "path\to\evidence_selection_mcq.json" ^
  --backfill_related_only
```

## 注意事项

### 1. 路径依赖较强

脚本默认路径写死在参数默认值里，且依赖仓库内 `question_generation.utils`。单独拷贝 `1.py` 到其他位置时，大概率需要同步修改：

- 输入输出路径
- `REPO_ROOT` 推断方式
- 仓库内依赖模块路径

### 2. LLM 不是必需，但部分功能依赖它

即使不传 `api_key`，脚本仍可运行，只要没有启用以下依赖模型的能力：

- `--use_llm_summarize`
- `--use_llm_counterfactual`
- `--enable_llm_judge`
- 默认开启的 `--use_llm_why_followup`

如果不希望调用 LLM 生成 follow-up reasons，需要显式关闭：

```bash
python 1.py --no-use_llm_why_followup
```

### 3. 多进程数量需要结合机器资源调整

默认 `--processes 50`，对 CPU、内存、API 并发都会有压力。机器资源不足时建议下调。

### 4. 文件编码

脚本使用 `utf-8` 读写 JSON。当前文件里存在较多中文注释和部分乱码文本，通常不影响主逻辑，但后续维护时建议统一整理编码。

## 适合进一步补充的内容

如果后续要把这个脚本长期维护下去，建议继续补两类文档：

- 给出一个最小输入 JSON 样例
- 给出一个最小输出 JSON 样例

这样新同学接手时，会比只看参数更容易理解数据结构。
