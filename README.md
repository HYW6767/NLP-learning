# Transformer_learning

NLP / Transformer 学习工作区。**只放 Transformer / NLP 主线的内容**。

> **当前阶段**：阶段 0（tokenizer 基础）→ 阶段 1（手写 Transformer）
> **学习路线**：见 [`notes/transformer/NLP学习路径.md`](notes/transformer/NLP学习路径.md)

## 目录结构

```
~/Transformer_learning/
├── README.md                   # 本文件
├── inbox/                      # 收件箱：随手存的先扔这，每周清一次
├── notes/                      # 笔记（符号链接 → /mnt/f/lingrui/ML/notes）
│   ├── transformer/            # Transformer / NLP 主线
│   ├── cv/                     # 视觉（ResNet、去雨）
│   └── misc/                   # 杂记
├── papers/                     # 论文译文 + 图 + PDF（扁平放，不分子目录）
├── code/                       # 代码（只放 NLP 主线）
│   ├── from_scratch/           # ★ 手写实现（阶段 1）
│   │   ├── attention/          # 缩放点积注意力
│   │   ├── multi_head/         # 多头注意力
│   │   ├── encoder/            # Encoder 层 + 位置编码
│   │   └── full_model/         # 完整模型 + toy 任务
│   └── cmrc2018_qa/            # QA 微调（阶段 3）
├── data/                       # 数据集
│   ├── cmrc2018/               # 小数据集实放
│   └── _linked/                # 大数据软链接（指向 /mnt/f，不占 WSL 空间）
├── experiments/                # 实验产物
│   ├── runs/                   # 每次训练一个目录：2026-11-11_mlm-baseline/
│   ├── results/                # 图表、对比图
│   └── logs/
├── resources/                  # 课程、书、PDF（只读）
│   ├── pdfs/
│   └── courses/
└── archive/                    # 归档：不用了但不想删的
```

## 范围约定

**这个目录只放 Transformer / NLP 主线的内容。**

| 放这里 | 不放这里 |
|---|---|
| Transformer / BERT 相关笔记 | Titanic 等旧课程练习 |
| 手写 Transformer 代码 | LSTM demo 等试水代码 |
| CMRC2018 / QA 项目 | 与 NLP 无关的实验 |
| NLP 论文译文 | — |

**以前的练习统一放 `~/practice/`**，不要混进来：

```
~/practice/
├── pytorch_basics/             # 阶段 0 试水（basic.py）
└── ...                         # 以后其他练习
```

## 代码约定

| 规则 | 说明 |
|---|---|
| 一个子目录 = 一个可运行单元 | 进去就能 `python xxx.py`，不依赖上级 |
| 实验产物写 `experiments/` | 一次实验一个 `runs/<日期>_<名字>/`，含 config + log + checkpoint |
| `data/_linked/` 是软链接 | **不要往里写东西**，会写到 Windows 盘 |
| `papers/` 保持扁平 | 几篇译文共用 `paper_images/`，拆子目录会断图 |

## 环境

| 项 | 路径 |
|---|---|
| Python | `~/miniconda3/envs/NLP/bin/python`（3.11.14） |
| 主要依赖 | transformers 4.57.6 / torch 2.9.1+cu128 |
| QA 模型 | `/mnt/f/hf-models/uer-roberta-base-chinese-extractive-qa/` |

## 注意

本目录在 WSL 的 ext4 里，**Windows 程序打不开**：

- **笔记**：`notes/` 是符号链接，真实位置在 `F:\lingrui\ML\notes`，用 Obsidian 打开 `F:\lingrui\ML` 即可
- **代码**：用 VS Code Remote-WSL（`code ~/Transformer_learning`）
