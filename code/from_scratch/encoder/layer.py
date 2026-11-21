import torch.nn as nn

from .ffn import FeedForward

from ..multi_head.mha import MultiHeadAttention

class AddNorm(nn.Module):
    def __init__(self,d_model,dropout=0.1):
        super().__init__()
        self.layernorm=nn.LayerNorm(d_model,eps=1e-12)
        self.dropout=nn.Dropout(dropout)

    def forward(self,x,sublayer_output):
        out=self.layernorm(x+self.dropout(sublayer_output))
        return out


class EncoderLayer(nn.Module):
    def __init__(self,h,d_model,dropout=0.1):
        super().__init__()
        self.mha=MultiHeadAttention(h,d_model,dropout)
        self.ffn=FeedForward(d_model,dropout=dropout)
        self.addnorm1=AddNorm(d_model,dropout)
        self.addnorm2=AddNorm(d_model,dropout)
    def forward(self,x,mask=None):
        out1=x
        out1=self.mha(out1,mask)
        out1=self.addnorm1(x,out1)
        out2=out1
        out2=self.ffn(out2)
        out2=self.addnorm2(out1,out2)
        return out2