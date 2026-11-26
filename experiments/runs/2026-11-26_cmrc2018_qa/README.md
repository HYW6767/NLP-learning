# 2026-11-26 · CMRC2018 QA 基线

## 一、实验目标

用现成的中文抽取式问答模型在 CMRC2018 validation 上跑出 EM/F1，作为后续自己实现的对照基准。

不做训练——只做**推理 + 评估**，验证整个 QA 流程（编码 → 检索 span → 截取答案 → 算指标）是否正确。

## 二、环境与配置

| 项 | 值 |
|---|---|
| Python | 3.11.14（`~/miniconda3/envs/NLP/bin/python`） |
| torch | 2.9.1+cu128 |
| transformers | 4.57.6 |
| datasets | **2.21.0**（必须 `<3.0`，否则 hub 升级会破坏 transformers） |
| GPU | RTX 5070 Laptop (sm_120) |
| 模型 | `/mnt/f/hf-models/uer-roberta-base-chinese-extractive-qa`（101,678,594 参数） |

数据：CMRC2018（HF `datasets` 下载到 `data/cmrc2018/`）

| split | 条数 |
|---|---|
| train | 10,142 |
| validation | 3,219 |
| test | 1,002 |

推理参数：

| 参数 | 值 |
|---|---|
| `max_length` | 512（模型上限） |
| `truncation` | `only_second`（只截 context） |
| `max_answer_length` | 100 |

## 三、结果

```
validation 3219 条
EM: 0.6073   (60.73%)
F1: 0.8343   (83.43%)
耗时: ~107 秒（30 条/秒）
```

| 指标 | 本基线 | 官方参考 | 差距 |
|---|---|---|---|
| EM | **60.73%** | 68% | -7.3 |
| **F1** | **83.43%** | 86% | **-2.6** |

**F1 接近官方，EM 差距更大**——这个模式说明模型找到了正确区域，但边界不够精确。

## 四、数据本身的特点（影响实现）

实测 CMRC2018 validation：

| 项 | 数值 |
|---|---|
| context 长度 | min 276 / max 980 / mean 510 / 中位数 455 |
| question 长度 | min 6 / max 60 / mean 16 |
| 答案长度 | min 1 / max 87 / mean 10.7 |
| **context 超过 512 字** | **40.1%** |
| **答案含内部空格** | 2.45% |

两个关键事实：

1. **100% 的样本有多个标准答案**（同一答案的多次标注），且**标法可能不同**
   - 例：`['村雨城', '村雨城', '任天堂游戏谜之村雨城']`
   - 评测必须「任一匹配就算对」，只取第一个会低估 6.5 个百分点

2. **`max_length=512` 会截断 37.1% 的样本，导致 4.7% 的答案丢失**
   - 这 4.7% 是必然答错的，是 EM 的天然天花板

## 五、实现踩过的坑

### 5.1 相对导入

`from .config import ...` 需要包上下文，必须：

```bash
cd ~/NLP-learning/code
python -m cmrc2018_qa.baseline
```

直接 `python baseline.py` 会 `ImportError: attempted relative import with no known parent package`。

### 5.2 `offset_mapping` 的坐标系

`offset_mapping[i] = (char_start, char_end)`，但**相对各自原始字符串**：

- `sequence_ids == 0` 的 token → 下标相对 **question**
- `sequence_ids == 1` 的 token → 下标相对 **context**

所以截答案用 `context[cs:ce]`，**不能**用 `(question + context)[cs:ce]`（实测会错位）。

### 5.3 `argmax` 在切片上返回相对下标

```python
# 错
end_idx = end_logits[start_idx:start_idx+100].argmax()      # 返回 0~99

# 对
end_idx = start_idx + end_logits[start_idx:start_idx+100].argmax()
```

实测：`start_idx=34`，`el[34:134].argmax()=1`，不加偏移会得到 `end_idx=1`，答案变成空串。

### 5.4 `masked_fill` 的 mask 语义

```python
masked_fill(mask, value)   # mask 为 True 的位置被填充
```

要排除「不是 context」的位置，得用 `~ctx_mask`（取反）。

### 5.5 device 对齐

`torch.tensor(...)` 默认在 CPU，而模型输出在 CUDA——`masked_fill` 会报：

```
RuntimeError: expected self and mask to be on the same device
```

### 5.6 `torch.tensor(生成器)` 不支持

```python
torch.tensor(s == 1 for s in seq)       # ✗ RuntimeError: Could not infer dtype of generator
torch.tensor([s == 1 for s in seq])     # ✓ 先转 list
```

### 5.7 `gold_answer` 返回的是 list

`answers["text"]` 本身就是 list，不是字符串。`metrics.evaluate` 必须支持多答案。

### 5.8 性能：手写 for 循环找最大值很慢

```python
# 慢（176 ms/条）：每次比较触发 GPU→CPU 同步
for i, v in enumerate(start_logits):
    if v > best: ...

# 快（23 ms/条）：一次同步
start_idx = start_logits.argmax()
```

**7.6 倍差距**。

## 六、错误分析

前 5 条错误里，**4 条是边界问题**，1 条是真错：

| # | pred | gold | 类型 |
|---|---|---|---|
| 1 | `'锣鼓经是大陆传统器乐及戏曲...'` | `'大陆传统器乐及戏曲...'` | start 提前 |
| 2 | `'「锣鼓点」'` | `'锣鼓点'` | 多截书名号 |
| 3 | `'戏曲锣鼓所运用的敲击乐器主要分为鼓、锣、钹和板四类型'` | `'鼓、锣、钹和板'` | 范围过大 |
| 4 | `'铁路沿线设有大家洼站、寒亭站...'` | `'大家洼站、寒亭站...'` | start 提前 |
| 5 | `'葡萄牙'` | `'巴西'` | **真错（模型知识）** |

**初步推测**：`start` 和 `end` 是分别 argmax 的，两个决策独立，组合不一定最优。

> ⚠️ 这个推测**后来被实测推翻**，见第八节。

## 七、下一步

~~联合搜索 (start, end)~~ —— **已实测验证无效，见第八节**

| 方向 | 预期收益 | 成本 |
|---|---|---|
| ① 滑动窗口处理超长 context | 最多 +4.7% | 高 |
| ② 换成更大的模型 | 未知 | 低（但要下载） |
| ③ 接受当前基线 | — | 0 |

**推荐 ③**：60.73 / 83.43 已经接近官方（68 / 86），对「验证流程是否跑通」这个目标来说足够了。

## 八、补充验证：联合搜索为什么无效

### 8.1 假设

第六节推测「边界问题来自 start/end 分别 argmax」，于是设计**联合搜索**：

```
取 start_logits[s] + end_logits[e] 最大的 (s, e)
约束：e >= s，e - s < max_answer_length，两者都在 context 段
```

### 8.2 实现方式

构造 `(L, L)` 的分数矩阵，用 broadcast 一次算完：

```
scores[s][e] = start_logits[s] + end_logits[e]
```

加上约束 mask 后取全局 argmax，用 `flat // L`（行）和 `flat % L`（列）还原二维下标。

复杂度 `O(L²)`，L=512 时约 26 万次比较，GPU 上 1~3 ms。

### 8.3 实测结果（200 条）

| 方法 | EM | F1 | ms/条 |
|---|---|---|---|
| 分别 argmax（当前实现） | **56.00%** | **84.59%** | 38 |
| 联合搜索 | **56.00%** | **84.59%** | 50 |

**EM / F1 完全一样，改对的样本 0 条，只慢了 1.32 倍。**

### 8.4 为什么无效

`argmax_{s,e} ( a[s] + b[e] )` 在没有 `e >= s` 约束时**是可分离的**：

```
argmax_s a[s]  +  argmax_e b[e]
```

和分别 argmax **完全等价**。

有约束时理论上可能不同，但实测说明：end 几乎总是落在 start 之后，约束很少真正生效。

### 8.5 修正后的结论

**边界问题的根因不是搜索策略，而是模型自己的判断。**

看那条典型错误：

```
pred = '锣鼓经是大陆传统器乐及戏曲里面常用的打击乐记谱方法，以中文...'
gold = '大陆传统器乐及戏曲里面常用的打击乐记谱方法'
```

模型给「锣」的 `start_logit` 就是比「大」高——**它认为答案从「锣」开始**。

联合搜索无论怎么搜，只要这个判断不变，结果就不会变。

### 8.6 教训

**「理论上更好」不等于「实际更好」。**

这个验证只花了不到 5 分钟，却避免了一个错误的优化方向被写进日志、浪费后续时间。

以后任何优化前，先做小样本（100~200 条）对比实验，用数字说话。

## 九、产物

无 checkpoint（未训练）。

代码：

- `code/cmrc2018_qa/config.py` — 路径常量
- `code/cmrc2018_qa/data.py` — 加载数据
- `code/cmrc2018_qa/metrics.py` — EM / F1
- `code/cmrc2018_qa/predict.py` — 单条推理
- `code/cmrc2018_qa/baseline.py` — 组装 + 评估

## 相关文件

- 本日志：`experiments/runs/2026-11-26_cmrc2018_qa/README.md`
- 数据：`data/cmrc2018/`（26 MB，不入库）
- 上一阶段：`experiments/runs/2026-11-21_toy_task/`
