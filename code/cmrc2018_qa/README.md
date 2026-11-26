# cmrc2018_qa

CMRC2018 抽取式问答（阶段 3）。

## 目标

1. **先用现成模型跑通基线**，得到 EM/F1 标准数
2. 理解抽取式 QA 的完整流程（offset 映射、span 提取、指标计算）
3. 之后再考虑自己实现 BERT QA

## 文件职责

| 文件 | 职责 | 状态 |
|---|---|---|
| `config.py` | 路径和常量 | ✅ |
| `data.py` | 加载 CMRC2018 | ✅ |
| `metrics.py` | EM / F1（char-level） | ✅ |
| `predict.py` | 单条推理 | ✅ |
| `baseline.py` | 组装 + 评估主流程 | ✅ |

**已完成，基线数字见下。**

## 数据

```
data/cmrc2018/
├── cmrc2018/          # HF datasets 的 arrow 缓存（22MB）
└── downloads/         # 原始下载文件（4.7MB）
```

| split | 条数 |
|---|---|
| train | 10,142 |
| validation | 3,219 |
| test | 1,002 |

单条格式：

```python
{
  'id': 'TRAIN_186_QUERY_0',
  'context': '范廷颂枢机...',
  'question': '范廷颂是什么时候被任为主教的？',
  'answers': {'text': ['1963年'], 'answer_start': [30]},   # 字符下标
}
```

## 模型

`/mnt/f/hf-models/uer-roberta-base-chinese-extractive-qa/`

官方在 CMRC2018 dev 上的数字约 **EM 68% / F1 86%**，可作为实现正确性的参照。

## 运行方式

从 `code/` 目录用模块方式运行：

```bash
cd ~/NLP-learning/code
~/miniconda3/envs/NLP/bin/python -m cmrc2018_qa.baseline
```

## 三个必须处理的坑

| # | 坑 | 正确做法 |
|---|---|---|
| 1 | 答案从问句里截 | 用 `sequence_ids` 过滤，只允许落在 context 段 |
| 2 | `end < start` | `end_idx = start_idx + end_logits[start_idx:start_idx+max_len].argmax()`（注意**必须加回 `start_idx`**，切片 argmax 返回的是相对下标）|
| 3 | `decode` 带空格 | 用 `offset_mapping` 从**原文 context** 截取，不要 decode token |

> 补充：曾尝试「找 `start + end` 最大的组合」（联合搜索），**实测 EM/F1 完全不变**。
> 因为 `argmax(a[s] + b[e])` 在无约束时可分离，等价于分别 argmax。不要再试。

## 结果

```
validation 3219 条
EM: 60.73%
F1: 83.43%
耗时: ~107 秒（30 条/秒）
```

| 指标 | 本实现 | 官方参考 | 差距 |
|---|---|---|---|
| EM | **60.73%** | 68% | -7.3 |
| **F1** | **83.43%** | 86% | **-2.6** |

**F1 接近官方，EM 差 7.3**——错误样本 80% 是边界问题。

⚠️ **已验证：联合搜索 start/end 无效**（EM/F1 完全不变，只慢 1.32 倍）。
根因是模型自己的判断（认为 `'锣'` 比 `'大'` 更像答案起点），不是搜索策略。

完整分析和踩过的 8 个坑见 `experiments/runs/2026-11-26_cmrc2018_qa/README.md`。

## 环境注意

`datasets` 必须 `<3.0`，否则会把 `huggingface-hub` 升到 2.x，导致 `transformers 4.57` 无法 import。

```bash
pip install "huggingface-hub==0.36.2" "datasets<3.0"
```
