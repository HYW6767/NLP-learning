# code/cmrc2018_qa/__init__.py
import os

# 默认离线（数据模型都已下载好）。需要联网时：HF_ONLINE=1 python -m ...
if os.environ.get("HF_ONLINE") != "1":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")