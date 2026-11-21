import torch
import torch.nn as nn

import math


class PositionalEncoding(nn.Module):
    def __init__(self,d_model,max_len=512,dropout=0.1):
        super().__init__()
        pe=torch.zeros(max_len,d_model)
        pos=torch.arange(0,max_len).unsqueeze(1).float()
        
        div_term=torch.exp(torch.arange(0,d_model,2).float()/d_model*(-math.log(10000)))
        pe[:,0::2]=torch.sin(pos*div_term)
        pe[:,1::2]=torch.cos(pos*div_term)
        self.register_buffer("pe", pe)

        self.dropout=nn.Dropout(dropout)
    def forward(self,x):
        x=x+self.pe[:x.size(1)]
        x=self.dropout(x)
        return x
