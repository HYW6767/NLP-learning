"""EM / F1 指标（char-level）。

中文按【字】算，不是按 token。
"""

from collections import Counter


def normalize(s: str) -> str:
    """归一化：去首尾空白。

    第一版够用。如果 EM 偏低，可以考虑再加：
        - 全角转半角
        - 去标点
    但 CMRC2018 官方评测只做 strip，先别过度处理。
    """
    return s.strip()




def exact_match(pred: str, gold: str) -> int:
    """完全一致返回 1，否则 0。

    提示: normalize(pred) == normalize(gold)
    """
    if pred==gold:
        return 1
    else:
        return 0


def f1_score(pred: str, gold: str) -> float:
    """按字算 F1。

    步骤:
        1. pred_chars = Counter(normalize(pred))
        2. gold_chars = Counter(normalize(gold))
        3. 交集 = sum((pred_chars & gold_chars).values())
        4. 如果交集 == 0: 返回 0.0
        5. P = 交集 / len(pred)
           R = 交集 / len(gold)
           F1 = 2*P*R / (P+R)
    """
    pred_chars=Counter(normalize(pred))
    gold_chars =Counter( normalize(gold)   ) 
    intersection=sum((pred_chars&gold_chars).values())
    if intersection==0:
        return 0.0
    else:
        P=intersection/len(pred)
        R=intersection/len(gold)
        f1=(2*P*R)/(P+R)
        return f1


    


def evaluate(preds: list, golds: list) -> dict:
    """批量评估。

    Args:
        preds: 预测答案列表
        golds: 标准答案列表

    Returns:
        {"em": float, "f1": float, "n": int}
    """
    correct=0
    f1=0
    n=len(preds)
    for i,v in enumerate(preds):
        gs=golds[i]
        if isinstance(gs, str):
            gs=[gs]
        correct+=max(exact_match(v,g) for g in gs)
        f1+=max(f1_score(v,g) for g in gs)
    f1=f1/n
    em=correct/n
    return {"em":em,"f1":f1,"n":n}



def demo():
    """自检：用手算过的例子验证。"""
    cases = [
        ("1963年", "1963年", 1, 1.0),
        ("1963", "1963年", 0, 0.889),      # P=1.0, R=0.75 -> F1=0.857
        ("完全错的", "1963年", 0, 0.0),
    ]
    for pred, gold, want_em, want_f1 in cases:
        em = exact_match(pred, gold)
        f1 = f1_score(pred, gold)
        ok = (em == want_em) and (abs(f1 - want_f1) < 0.01)
        print(f"  pred={pred!r:10s} gold={gold!r:10s} "
              f"EM={em} F1={f1:.3f}  {'✓' if ok else '✗ 期望 F1=' + str(want_f1)}")


if __name__ == "__main__":
    demo()
