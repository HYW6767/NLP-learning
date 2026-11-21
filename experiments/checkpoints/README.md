# checkpoints 目录规范

存放训练产生的模型权重。**一个任务一个子目录**，不要混放。

## 目录结构

```
experiments/checkpoints/
├── README.md               # 本文件
├── toy_task/               # 序列反转实验
│   ├── best.pt
│   ├── last.pt
│   └── config.json
└── cmrc2018_qa/            # CMRC2018 问答微调
    ├── best.pt
    ├── last.pt
    └── config.json
```

## 命名约定

**固定文件名**（代码里写死这两个名字，不用记）：

| 文件名 | 含义 | 用途 |
|---|---|---|
| `best.pt` | 验证集表现最好的模型 | 最终评测 / 推理 |
| `last.pt` | 最后一次保存 | 断点续训 |

**可选文件名**：

| 文件名 | 含义 |
|---|---|
| `epoch_5.pt` / `step_1000.pt` | 定期存档，用于回溯 |
| `baseline.pt` | 对照实验的基线 |

## 每个任务目录必须包含

1. **`best.pt`** — 用 `torch.save(model.state_dict(), ...)`
2. **`config.json`** — 超参数，重建模型时需要

`config.json` 示例：

```json
{
  "vocab_size": 20,
  "d_model": 64,
  "h": 4,
  "n_layer": 2,
  "max_len": 16
}
```

> 保存 checkpoint 时**不要用 `torch.save(model)`**，用 `state_dict`。
> 加载时先按 `config.json` 重建模型，再 `load_state_dict`。

## 加载示例

```python
import json
import torch
from from_scratch.full_model.transformer import Transformer

d = "experiments/checkpoints/toy_task"
cfg = json.load(open(f"{d}/config.json"))
model = Transformer(**cfg)
model.load_state_dict(torch.load(f"{d}/best.pt", map_location="cpu"))
model.eval()
```

## 磁盘占用参考

| 模型 | 参数量 | 文件大小（fp32） |
|---|---|---|
| toy_task（d_model=64） | ~10 万 | ~0.4 MB |
| EncoderLayer（768） | 708 万 | ~27 MB |
| BERT base（12 层） | 1.01 亿 | ~387 MB |

**BERT base 存一次就 387 MB**，所以：

- 只保存 `best` 和 `last`，不要每轮都存
- 需要历史版本时用 `epoch_N.pt`，并定期清理
- 训练日志放 `experiments/runs/`，不要和权重混在一起

## 清理策略

训练多轮后 `checkpoints/` 会膨胀。建议：

```bash
# 看各任务占多少
du -sh ~/Transformer_learning/experiments/checkpoints/*/

# 只保留 best 和 last，删掉中间的 epoch 存档
find ~/Transformer_learning/experiments/checkpoints -name "epoch_*.pt" -delete
```

## 和其他目录的分工

```
experiments/
├── checkpoints/    # 模型权重（本目录）
├── runs/           # 每次训练一个子目录：日志、loss 曲线数据
├── results/        # 图表、对比图（给人看的）
└── logs/           # 临时日志
```

**权重和日志分开放**——日志小、可以随便删；权重是成果，要留着。
