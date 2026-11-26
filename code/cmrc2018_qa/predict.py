"""单条推理。

这是整个基线里最难的部分。
"""
import torch


def encode(tok, context, question, max_length=512):
    """编码成模型输入。

    关键参数:
        return_offsets_mapping=True  -> 拿 token <-> 字符 的映射
        truncation="only_second"     -> 只截 context，不截问句

    返回的 enc 里:
        input_ids:      (1, L)
        attention_mask: (1, L)
        offset_mapping: (1, L, 2)  每个 token 对应的 (char_start, char_end)
        sequence_ids:   list       每个 token 属于哪段：0=question, 1=context, None=special
    """



    

    enc = tok(question, context, return_tensors="pt", return_offsets_mapping=True,max_length=max_length,truncation="only_second")




    return enc


def predict_answer(model, tok, context, question, max_length=512):
    """返回 (answer_text, char_start, char_end)。

    步骤:
        1. enc = encode(...)
        2. out = model(input_ids=..., attention_mask=...)
           start_logits, end_logits 形状都是 (1, L)
        3. 关键：构造合法 mask
           - 只用 context 段：seq_ids == 1
           - start 和 end 都要在 context 段内
        4. 找最佳的 (start, end)：
           - 遍历所有 start，对每个 start 找 end >= start 且 end - start < max_answer_len
           - 取 start_logit + end_logit 最大的组合
           （简单版：直接 start.argmax() 和 end.argmax()，但要加 end >= start 检查）
        5. 用 offset_mapping 把 token 下标转成字符下标：
           - char_start = offset_mapping[0][start_token][0]
           - char_end   = offset_mapping[0][end_token][1]
        6. 从原文截取：context[char_start:char_end]

    注意:
        - 不要用 tok.decode()，会带空格
        - 如果 context 被截断（超长），需要滑动窗口，第一版可以先跳过
    """

    enc =encode(tok,context,question,max_length)

    out=model(input_ids=enc["input_ids"].to("cuda"),attention_mask=enc["attention_mask"].to("cuda"))
    
    


    ctx_mask=torch.tensor(list(s==1 for s in enc.sequence_ids(0))).to("cuda")
    offset_mapping=enc["offset_mapping"]
    start_logits=out.start_logits[0].masked_fill(~ctx_mask,-1e9)
    end_logits=out.end_logits[0].masked_fill(~ctx_mask,-1e9)
    # start_idx=0
    # start_conf=-1e9
    
    max_answer_length=100
    # for i,v in enumerate(start_logits):
    #     if v>start_conf:
    #         start_idx=i
    #         start_conf=v
    # end_idx=start_idx
    # end_conf=-1e9
    # for i,v in enumerate(end_logits):
    #     if i<= start_idx:
    #         continue
    #     else:
    #         if v>end_conf and i-start_idx<=max_answer_length:
    #             end_idx=i
    #             end_conf=v

    start_idx=start_logits.argmax(dim=-1)
    end_idx=start_idx+end_logits[start_idx:start_idx+max_answer_length].argmax(dim=-1)
    best_start_end=None

    


    

    char_start = offset_mapping[0][start_idx][0].item()
    char_end = offset_mapping[0][end_idx][1].item()
    answer=context[char_start:char_end]
    return (answer,char_start,char_end)

    


    


def batch_predict(model, tok, examples, max_length=512):
    """批量推理。

    Args:
        examples: 可迭代的 dict，至少有 context / question

    Returns:
        list[str] 预测答案
    """

    answers=[]

    for ex in examples:
        
        an,_,_=predict_answer(model,tok,ex["context"],ex["question"],max_length)
        answers.append(an)
    return answers
