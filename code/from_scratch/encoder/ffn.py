
import torch.nn as nn

class FeedForward(nn.Module):
    def __init__(self,d_model,d_ff=None,dropout=0.1):
        super().__init__()
        d_ff=d_ff or d_model*4
        self.L1=nn.Linear(d_model,d_ff)
        self.act=nn.GELU()
        self.dropout=nn.Dropout(dropout)
        self.L2=nn.Linear(d_ff,d_model)
    def forward(self,x):
        x=self.L1(x)
        x=self.act(x)
        x=self.dropout(x)
        x=self.L2(x)
        return x