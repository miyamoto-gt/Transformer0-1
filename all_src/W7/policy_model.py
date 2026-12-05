import os, sys
import torch
import torch.nn as nn
current_dir = os.path.dirname(os.path.abspath(__file__))
W2_DIR = os.path.abspath(os.path.join(current_dir, "..", "W2"))
sys.path.insert(0, W2_DIR)

from block import Block
from layernorm import LayerNorm

class PolicyMini(nn.Module):
    # 入口:各時刻の状態(4) → Linear → d_model
    # 胴体:W2 の Block をそのまま
    # 出口:d_model → Linear → 各時刻の行動 (dx, dy)
    def __init__(self, state_dim=4, action_dim=2, d_model=64, block_size=128, n_layer=4):
        super().__init__()
        self.block_size = block_size
        self.state_emb = nn.Linear(state_dim, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)      # 何番目の時刻か
        self.blocks = nn.ModuleList([Block(d_model, block_size) for _ in range(n_layer)])
        self.ln_f = LayerNorm(d_model)
        self.head = nn.Linear(d_model, action_dim)            # 回帰ヘッド(softmax なし)

    def forward(self, states, targets=None, mask=None):
        B, T, _ = states.shape
        pos = torch.arange(T, device=states.device)
        x = self.state_emb(states) + self.pos_emb(pos)        # (B,T,d)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        pred = self.head(x)                                   # (B,T,2)

        if targets is None:
            return pred, None
        # MSE。詰め物の時刻(mask=0)は数えない
        err = ((pred - targets) ** 2).sum(dim=-1)             # (B,T)
        loss = (err * mask).sum() / mask.sum()
        return pred, loss
