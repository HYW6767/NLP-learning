# NLP-learning

从零手写 Transformer 的学习项目。**只放 Transformer / NLP 主线的内容**。

> **当前进度**：阶段 0（tokenizer）✅ → 阶段 1（手写 Transformer）✅ → 阶段 2/3 待开始
> **实验记录**：见 [`experiments/runs/`](experiments/runs/README.md)

## 仓库内容

```
.
├── README.md
├── .gitignore
├── code/
│   └── from_scratch/               # 手写实现（阶段 1）
│       ├── attention/
│       │   └── attention.py        # 缩放点积注意力
│       ├── multi_head/
│       │   └── mha.py              # 多头注意力
│       ├── encoder/
│       │   ├── ffn.py              # 前馈网络（4 倍扩展 + GELU）
│       │   ├── pe.py               # 正弦位置编码
│       │   └── layer.py            # EncoderLayer（Add&Norm + 两个子层）
│       └── full_model/
│           ├── transformer.py      # 完整模型（Embedding + PE + N×Layer + Norm）
│           └── toy_task.py         # 序列反转任务（验证训练效果）
└── experiments/
    ├── checkpoints/
    │   └── README.md               # 权重命名规范（权重文件本身不入库）
    └── runs/
        ├── README.md               # 实验索引
        └── 2026-11-21_toy_task/
            └── README.md           # 序列反转的完整实验日志（坍缩诊断 → 修复 → 长度泛化）
```

## 运行方式

包结构用**相对导入**，必须从 `code/` 目录以模块方式运行：

```bash
cd code
python -m from_scratch.full_model.toy_task
```

直接 `python toy_task.py` 会报 `ImportError: attempted relative import with no known parent package`——因为相对导入需要包上下文。

## 代码约定

| 规则 | 说明 |
|---|---|
| 一个子目录 = 一个可运行单元 | 进去就能跑，不依赖上级 |
| 实验产物写 `experiments/` | 一次实验一个 `runs/<日期>_<任务>/`，含日志 |
| 模型权重写 `checkpoints/` | 固定名 `best.pt` / `last.pt`，配 `config.json` |

## 实验记录

`experiments/runs/2026-11-21_toy_task/README.md` 记录了序列反转任务的完整过程：

| 阶段 | 配置 | 结果 |
|---|---|---|
| 第一次 | B=50 | 训练中期坍缩成常数输出，泛化 30% |
| 第二次 | B=1000，固定 L=12 | **100%** 泛化，但只对 L=12 有效 |
| 第三次 | 每轮随机单长度 | 短序列 55~65%，L=12 回落到 43% |
| 第四次 | **padding + mask，一个 batch 内混合长度** | 短序列 85~96%，L=12 79%，**整体 89%** |

关键结论：**数据量和数据多样性决定能否学到规则**，不是模型大小。

## 环境

| 项 | 版本 |
|---|---|
| Python | 3.11.14 |
| torch | 2.9.1+cu128 |
| transformers | 4.57.6 |
| GPU | RTX 5070 Laptop（sm_120） |

## 关于 `.gitignore`

仓库排除了以下内容（不推送到 GitHub）：

| 排除项 | 原因 |
|---|---|
| `__pycache__/`、`*.pyc` | Python 缓存 |
| `experiments/checkpoints/**/*.pth` | 模型权重，体积大且每次训练都变 |
| `notes`（符号链接） | 指向本地路径，clone 后失效 |
| `_10_notes_old/`、`.obsidian/` | 旧笔记 / 编辑器配置 |
| `*.bak`、`*.log` | 备份和日志 |

> GitHub 单文件上限 100MB。BERT base 的 checkpoint 约 387MB，一旦提交会无法 push 且很难从历史里删除，所以从一开始就排除。

**本地工作区另有**（不入库）：`notes/`（Obsidian 笔记）、`data/`（数据集）、`papers/`（论文）、`resources/`（课程）、`inbox/`、`archive/`。
