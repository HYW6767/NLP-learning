from ..attention.attention import attention
import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    def __init__(self,h,d_model,dropout=0.1):
        super(MultiHeadAttention,self).__init__()
        self.h=h
        self.d_model=d_model
        if d_model%h==0:
            self.d_k=int(d_model/h)
        else:
            raise ValueError("d_model应该能被h整除")

        self.LQ=nn.Linear(d_model,d_model) 
        self.LK=nn.Linear(d_model,d_model) 
        self.LV=nn.Linear(d_model,d_model)  
        
        self.L=nn.Linear(d_model,d_model)   
        self.drop=nn.Dropout(dropout)
        
    def forward(self,x:torch.Tensor,mask=None):
        B, L, _ = x.shape
        Q=self.LQ(x).reshape(B,L,self.h,self.d_k).transpose(1, 2)
        K=self.LK(x).reshape(B,L,self.h,self.d_k).transpose(1, 2)
        V=self.LV(x).reshape(B,L,self.h,self.d_k).transpose(1, 2)

        out=attention(Q,K,V,mask)
        out=self.drop(out)


        out=out.transpose(1,2).reshape(B,L,self.d_model)
        out=self.L(out)
        
        return out