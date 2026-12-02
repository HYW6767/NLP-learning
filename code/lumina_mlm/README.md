# lumina_mlm

从 `~/lumina_for_freshmen/main/` 复制过来的 **MLM 链路**，用于阶段 2 的填空练习。

> 原项目保留不动（那是课程作业仓库，有它自己的 git）。

## 来源

| 原路径 | 现路径 | 行数 |
|---|---|---|
| `models/Transformer/tokenizer/tokenizer.py` | `models/Transformer/tokenizer/tokenizer.py` | 775 |
| `models/Transformer/embedding/embedding.py` | `models/Transformer/embedding/embedding.py` | 74 |
| `models/Transformer/modules/modules.py` | `models/Transformer/modules/modules.py` | 359 |
| `models/Transformer/head/heads.py` | `models/Transformer/head/heads.py` | 96 |
| `models/Transformer/modeling/modeling.py` | `models/Transformer/modeling/modeling.py` | 290 |
| `loaders/mlm.py` | `loaders/mlm.py` | 192 |
| `tasks/MLM_PreTrain/mlm.py` | `tasks/MLM_PreTrain/mlm.py` | 78 |
| `metrics/implementations/token_accuracy.py` | `metrics/implementations/token_accuracy.py` | 67 |
| `metrics/core/base.py` | `metrics/core/base.py` | 20 |
| `metrics/process/inputs.py` | `metrics/process/inputs.py` | 196 |

**合计 2149 行**（含 15 个空的 `__init__.py`）。

## 改过什么

只有一处：`metrics/implementations/token_accuracy.py` 的两行 import

```python
# 原来（依赖项目顶层 metrics 包）
from metrics.core.base import Metric
from metrics.process.inputs import process_logits_labels

# 改成
from ..core.base import Metric
from ..process.inputs import process_logits_labels
```

其余文件**原样复制**——`modeling.py` 的 `from ..embedding.embedding import ...` 不用改，因为目录结构保持了一致。

## 依赖情况（实测）

10 个模块全部能 import：

| 模块 | 项目内依赖 |
|---|---|
| `tokenizer.py` | **无**（只 torch / re / unicodedata） |
| `embedding.py` | **无** |
| `modules.py` | **无** |
| `heads.py` | **无** |
| `modeling.py` | 三个同项目文件（相对导入，结构一致即可） |
| `loaders/mlm.py` | **无** |
| `tasks/MLM_PreTrain/mlm.py` | **无** |
| `metrics/*` | 同项目 `core` / `process`（已一并复制） |

## 待填清单

| 文件 | 待填 | 说明 |
|---|---|---|
| `models/Transformer/tokenizer/tokenizer.py` | **15** | 当前在做 |
| `models/Transformer/modules/modules.py` | 14 | 阶段 1 的成果可直接搬 |
| `models/Transformer/modeling/modeling.py` | 6 | |
| `loaders/mlm.py` | 5 | MLM 掩码逻辑 |
| `models/Transformer/head/heads.py` | 4 | |
| `models/Transformer/embedding/embedding.py` | 2 | |
| `metrics/implementations/token_accuracy.py` | 2 | |
| `tasks/MLM_PreTrain/mlm.py` | 1 | |
| `metrics/core/base.py` | 5 | **抽象基类，不用填** |

**实际要填：49 处**

## 运行方式

从 `code/` 目录以模块方式导入：

```bash
cd ~/NLP-learning/code
python -c "from lumina_mlm.models.Transformer.tokenizer.tokenizer import ExampleTokenizer"
```

或写脚本时：

```python
import sys
sys.path.insert(0, "/home/pengz/NLP-learning/code")
from lumina_mlm.models.Transformer.tokenizer.tokenizer import ExampleTokenizer
```

### 快速验证

```python
from lumina_mlm.models.Transformer.tokenizer.tokenizer import ExampleTokenizer

tok = ExampleTokenizer("/mnt/f/hf-models/uer-roberta-base-chinese-extractive-qa/vocab.txt")
print(len(tok))                    # 21128
print(tok._basic_tokenize("范廷颂abc，def"))
# ['范', '廷', '颂', 'abc', '，', 'def']
```

## 已知的未完成函数

`ExampleTokenizer` 还剩 15 处（`tokenize` / `convert_tokens_to_ids` / `convert_ids_to_tokens` / `encode` / `decode`，加上 `QATokenizer` 的 10 个 offset 版本）。

`QATokenizer` 是阶段 3（QA）用的，可以放到之后再填。

## 与原项目的差异追踪

如果原项目有更新，可以用 diff 对比：

```bash
diff -r ~/lumina_for_freshmen/main/models/Transformer \
        ~/NLP-learning/code/lumina_mlm/models/Transformer
```

除了 `__init__.py` 和 `token_accuracy.py` 的两行 import，其余应该完全一致。
