# NLP-learning

从零手写 Transformer 的学习项目。**只放 Transformer / NLP 主线的内容**。

> **当前进度**：阶段 0（tokenizer 概念）✅ → 阶段 1（手写 Transformer）✅ → **阶段 2（MLM 链路，进行中）** → 阶段 3（QA 基线已跑通）
> **实验记录**：见 [`experiments/runs/`](experiments/runs/README.md)

## 仓库内容

```
.
├── README.md
├── .gitignore
├── code/
│   ├── from_scratch/               # 手写实现（阶段 1）
│   │   ├── attention/
│   │   │   └── attention.py        # 缩放点积注意力
│   │   ├── multi_head/
│   │   │   └── mha.py              # 多头注意力
│   │   ├── encoder/
│   │   │   ├── ffn.py              # 前馈网络（4 倍扩展 + GELU）
│   │   │   ├── pe.py               # 正弦位置编码
│   │   │   └── layer.py            # EncoderLayer（Add&Norm + 两个子层）
│   │   └── full_model/
│   │       ├── transformer.py      # 完整模型（Embedding + PE + N×Layer + Norm）
│   │       └── toy_task.py         # 序列反转任务（验证训练效果）
│   │
│   ├── cmrc2018_qa/                # CMRC2018 抽取式 QA 基线（阶段 3）
│   │   ├── config.py               # 路径常量
│   │   ├── data.py                 # 加载 CMRC2018
│   │   ├── metrics.py              # EM / F1（char-level，支持多答案）
│   │   ├── predict.py              # 单条推理（offset 映射 + span 提取）
│   │   └── baseline.py             # 组装 + 全量评估
│   │
│   └── lumina_mlm/                 # MLM 链路（阶段 2，从课程模板迁入）
│       ├── README.md               # 来源、依赖、待填清单
│       ├── models/Transformer/
│       │   ├── tokenizer/tokenizer.py    # ★ 当前在做
│       │   ├── embedding/embedding.py
│       │   ├── modules/modules.py        # 阶段 1 的成果能直接搬
│       │   ├── head/heads.py
│       │   └── modeling/modeling.py
│       ├── loaders/mlm.py          # MLM 掩码逻辑
│       ├── tasks/MLM_PreTrain/
│       └── metrics/                # token_accuracy + 依赖
│
└── experiments/
    ├── checkpoints/
    │   └── README.md               # 权重命名规范（权重文件本身不入库）
    └── runs/
        ├── README.md               # 实验索引
        ├── 2026-11-21_toy_task/
        │   └── README.md           # 序列反转的完整实验日志
        └── 2026-11-26_cmrc2018_qa/
            └── README.md           # QA 基线（EM 60.73 / F1 83.43）+ 8 个坑
```

## 运行方式

包结构用**相对导入**，必须从 `code/` 目录以模块方式运行：

```bash
cd code

# 手写 Transformer 的序列反转任务
python -m from_scratch.full_model.toy_task

# CMRC2018 QA 基线（全量 3219 条，约 107 秒）
python -m cmrc2018_qa.baseline
```

直接 `python toy_task.py` 会报 `ImportError: attempted relative import with no known parent package`——因为相对导入需要包上下文。

`lumina_mlm` 目前是**库**（没有 `main`），用 import 调用：

```python
import sys
sys.path.insert(0, "/home/pengz/NLP-learning/code")
from lumina_mlm.models.Transformer.tokenizer.tokenizer import ExampleTokenizer

tok = ExampleTokenizer("/mnt/f/hf-models/uer-roberta-base-chinese-extractive-qa/vocab.txt")
print(len(tok))                              # 21128
print(tok._basic_tokenize("范廷颂abc，def"))   # ['范', '廷', '颂', 'abc', '，', 'def']
```

## 代码约定

| 规则 | 说明 |
|---|---|
| 一个子目录 = 一个可运行单元 | 进去就能跑，不依赖上级 |
| 实验产物写 `experiments/` | 一次实验一个 `runs/<日期>_<任务>/`，含日志 |
| 模型权重写 `checkpoints/` | 固定名 `best.pt` / `last.pt`，配 `config.json` |

## 进度明细

### 阶段 1：手写 Transformer ✅

序列反转任务，最终 **序列级 100%、token 级 100%**（L=6~12），loss 0.4568。

| 轮次 | 配置 | 结果 |
|---|---|---|
| 第一次 | B=50 | 训练中期坍缩成常数输出，泛化 30% |
| 第二次 | B=1000，固定 L=12 | **100%** 泛化，但只对 L=12 有效 |
| 第三次 | 每轮随机单长度 | 短序列 55~65%，L=12 回落到 43% |
| 第四次 | **padding + mask，一个 batch 内混合长度** | 短序列 85~96%，L=12 79%，**整体 89%** |
| 第五次 | 500 轮 | 99.5% |
| 第六次 | **600 轮** | **100%** |

关键结论：**数据量和数据多样性决定能否学到规则**，不是模型大小。

### 阶段 2：MLM 链路（进行中）

从 `~/lumina_for_freshmen/main/` 迁入 `code/lumina_mlm/`（**原项目保留不动**）。

| 文件 | 待填 |
|---|---|
| `models/Transformer/tokenizer/tokenizer.py` | **15**（已填 12/27） |
| `models/Transformer/modules/modules.py` | 14 |
| `models/Transformer/modeling/modeling.py` | 6 |
| `loaders/mlm.py` | 5 |
| `models/Transformer/head/heads.py` | 4 |
| `models/Transformer/embedding/embedding.py` | 2 |
| `metrics/implementations/token_accuracy.py` | 2 |
| `tasks/MLM_PreTrain/mlm.py` | 1 |

**实际要填 49 处**（`metrics/core/base.py` 的 5 处是抽象基类，不用填）。

验收标准：**初始 loss ≈ ln(21128) ≈ 9.96**。如果明显不是这个数，说明 mask 位置或 label 的 `-100` 处理错了。

### 阶段 3：CMRC2018 QA 基线 ✅

| 指标 | 本实现 | 官方参考 |
|---|---|---|
| EM | **60.73%** | 68% |
| F1 | **83.43%** | 86% |

已实测否定「联合搜索 start/end」这个优化方向（EM/F1 完全不变）——根因是模型判断，不是搜索策略。详见实验日志。

## 环境

| 项 | 版本 |
|---|---|
| Python | 3.11.14 |
| torch | 2.9.1+cu128 |
| transformers | 4.57.6 |
| datasets | 2.21.0（必须 `<3.0`，否则 hub 升级会破坏 transformers） |
| GPU | RTX 5070 Laptop（sm_120） |

## 关于 `.gitignore`

仓库排除了以下内容（不推送到 GitHub）：

| 排除项 | 原因 |
|---|---|
| `__pycache__/`、`*.pyc` | Python 缓存 |
| `experiments/checkpoints/**/*.pth` | 模型权重，体积大且每次训练都变 |
| `notes`（符号链接） | 指向本地路径，clone 后失效 |
| `_10_notes_old/`、`.obsidian/` | 旧笔记 / 编辑器配置 |
| `data/cmrc2018/` | 数据集，可用脚本重新下载 |
| `*.bak`、`*.log` | 备份和日志 |

> GitHub 单文件上限 100MB。BERT base 的 checkpoint 约 387MB，一旦提交会无法 push 且很难从历史里删除，所以从一开始就排除。

**本地工作区另有**（不入库）：`notes/`（Obsidian 笔记）、`data/`（数据集）、`papers/`（论文）、`resources/`（课程）、`inbox/`、`archive/`。
