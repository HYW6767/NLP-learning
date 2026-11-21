import torch.nn as nn
import torch
from ..encoder.layer import EncoderLayer
from ..encoder.pe import PositionalEncoding

class Transformer(nn.Module):
    def __init__(self,vocab_size,d_model=768,dropout=0.1,h=12,n_layer=12,max_len=512):
        super().__init__()
        self.emb=nn.Embedding(vocab_size,d_model)
        self.pe=PositionalEncoding(d_model,max_len,dropout)
        self.encoder = nn.ModuleList([                    # ← ModuleList
            EncoderLayer(h, d_model, dropout) for _ in range(n_layer)
        ])
        self.norm=nn.LayerNorm(d_model,eps=1e-12)

    def forward(self,x,mask=None):
        x=self.emb(x)
        x=self.pe(x)
        for layer in self.encoder:
            x=layer(x,mask)
        x=self.norm(x)
        return x