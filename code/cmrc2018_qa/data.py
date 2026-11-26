"""加载 CMRC2018。

数据已下载到 data/cmrc2018/（HF datasets 的 arrow 缓存）。
"""
from datasets import load_dataset

from .config import DATA_CACHE


def load(split="validation"):
    """加载某个 split。

    Args:
        split: "train" | "validation" | "test"

    Returns:
        Dataset，字段: id, context, question, answers
        其中 answers 是 {"text": list[str], "answer_start": list[int]}，answer_start 是【字符】下标

    提示:
        load_dataset("cmrc2018", cache_dir=str(DATA_CACHE), split=split)
    """
    ds=load_dataset("cmrc2018", cache_dir=str(DATA_CACHE), split=split)

    return ds


def gold_answer(example):
    """取出标准答案（多个答案取第一个）。

    Returns:
        (text, char_start)
    """
    
    answers=example["answers"]
    text=answers["text"]
    char_start=answers["answer_start"]
    return (text,char_start)


if __name__ == "__main__":
    ds = load("validation")
    print(ds)
    ex = ds[0]
    print(ex["question"])
    print(ex["answers"])
