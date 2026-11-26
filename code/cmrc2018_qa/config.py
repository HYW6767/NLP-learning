"""路径和常量配置。

这个文件是确定好的，不需要改。
"""
from pathlib import Path

# ---------- 路径 ----------
# code/cmrc2018_qa/config.py  ->  parents[2] = 项目根
ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = Path("/mnt/f/hf-models/uer-roberta-base-chinese-extractive-qa")

DATA_CACHE = ROOT / "data" / "cmrc2018"

OUTPUT_DIR = ROOT / "experiments" / "runs"

# ---------- 推理参数 ----------
MAX_LENGTH = 512

# 长文档滑动窗口步长。第一版可以先不用（CMRC 的 context 大多不超过 512）
DOC_STRIDE = 128


def check():
    """启动前自检：模型和数据是否就位。"""
    print(f"项目根:  {ROOT}")
    print(f"模型目录: {MODEL_DIR}  {'✓' if MODEL_DIR.exists() else '✗ 不存在'}")
    print(f"数据缓存: {DATA_CACHE}  {'✓' if DATA_CACHE.exists() else '✗ 不存在'}")

    need = ["config.json", "pytorch_model.bin", "vocab.txt", "tokenizer_config.json"]
    for f in need:
        p = MODEL_DIR / f
        print(f"  {f:24s} {'✓' if p.exists() else '✗'}")


if __name__ == "__main__":
    check()
