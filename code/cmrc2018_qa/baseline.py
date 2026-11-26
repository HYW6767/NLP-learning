"""基线：用现成 HF 模型在 CMRC2018 上评估。

运行:
    cd ~/NLP-learning/code
    ~/miniconda3/envs/NLP/bin/python -m cmrc2018_qa.baseline
"""
import sys
import time

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from . import config, data, metrics, predict


def load_model():
    """加载 tokenizer + model，返回 (tok, model)。"""
    tok = AutoTokenizer.from_pretrained(str(config.MODEL_DIR), local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(
        str(config.MODEL_DIR), local_files_only=True
    )
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"模型已加载, device={device}")
    return tok, model


def main():
    config.check()
    print()

    tok, model = load_model()

    ds = data.load("validation")
    print(f"validation: {len(ds)} 条")
    print()

    t0 = time.time()
    preds, golds = [], []
    for i, ex in enumerate(ds):
        ans, _, _ = predict.predict_answer(model, tok, ex["context"], ex["question"])
        gold, _ = data.gold_answer(ex)
        preds.append(ans)
        golds.append(gold)

        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            speed = (i + 1) / elapsed
            eta = (len(ds) - i - 1) / speed
            print(f"  {i+1}/{len(ds)}  {speed:.1f} 条/秒  剩余 {eta:.0f}s")

    print()
    result = metrics.evaluate(preds, golds)
    print("=" * 50)
    print(f"EM: {result['em']:.4f}")
    print(f"F1: {result['f1']:.4f}")
    print(f"样本数: {result['n']}")
    print("=" * 50)
    print()
    print("参照: uer/roberta-base-chinese-extractive-qa 官方约 EM 68 / F1 86")

    # 打印几条错误的，方便分析
    print()
    print("=== 前 5 条错误 ===")
    n_err = 0
    for ex, p, g in zip(ds, preds, golds):
        if p not in g:
            print(f"  Q: {ex['question']}")
            print(f"     pred={p!r}")
            print(f"     gold={g!r}")
            print()
            n_err += 1
            if n_err >= 5:
                break


if __name__ == "__main__":
    main()
