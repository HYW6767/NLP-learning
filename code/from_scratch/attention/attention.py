import torch

import torch.nn.functional as F


# class Attention(nn.Module):
#     def __init__(self,dropout=0.1):
#         super(Attention,self).__init__()
        
          
#     def forward(self,x,mask):
#         Q=
#         out=((Q@K.t())/(K.dim())**0.5)@mask
#         F.softmax(out,dim=-1)
#         out=out@V
#         return out


def attention(Q,K,V,mask=None):
    out=((Q@K.transpose(-2, -1))/(K.size(-1))**0.5)
    if mask is not None:
        if mask.dim() == 2:
            mask = mask[:, None, None, :]
        out=out.masked_fill(mask==0,-1e9)
    out=F.softmax(out,dim=-1)
    out=torch.matmul(out, V)
    return out

