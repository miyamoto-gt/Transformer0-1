# 円に入った瞬間と、回っている途中(5歩後、10歩後)で、Attention がどの時刻を見ているかを調べる
# 例: uv run python check_attn.py mix
import os, sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from env import environment, MAX_STEP, HURDLE_RANGE
from policy_model import PolicyMini

tag = sys.argv[1] if len(sys.argv) > 1 else "mix"
ck = torch.load(os.path.join("temp", tag, "ckpt.pt"), weights_only=False)
model = PolicyMini(block_size=ck["block_size"])
model.load_state_dict(ck["model"])
model.eval()
mean, std, bs = ck["mean"], ck["std"], ck["block_size"]

def attn_last_row(x):
    # Block の中を手で通して、各層の Attention の重み P を取り出す
    # P: (1, n_head, T, T)。いちばん新しい時刻(最後の行)が、どの時刻をどれだけ見たか
    B, T, _ = x.shape
    h = model.state_emb(x) + model.pos_emb(torch.arange(T))
    rows = []
    for blk in model.blocks:
        a, P, _ = blk.attn(blk.ln1(h))
        rows.append(P[0, :, -1, :].mean(dim=0))         # ヘッドで平均 → (T,)
        h = h + a
        h = h + blk.ffn(blk.ln2(h))
    return torch.stack(rows)                             # (層, T)

OFFSETS = [0, 5, 10]   # 円に入った瞬間、5歩後、10歩後(回っている途中)
np.random.seed(123)
env = environment()
res = {k: [] for k in OFFSETS}   # k -> [(層, [今, 直前4つ, 最初の5つ, 残り])]
curves = []                       # 入った瞬間の例(図用)
for n in range(200):
    state = env.reset()
    hist = []
    done = False
    entry = None                  # 円に入った歩(hist の長さ)
    while not done:
        hist.append((state - mean) / std)
        x = torch.tensor(np.array(hist[-bs:]), dtype=torch.float32)[None]
        with torch.no_grad():
            pred, _ = model(x)
            # 円(中心から0.32)に入った最初の1歩を覚える
            if entry is None and np.linalg.norm(env.pos - env.center) <= HURDLE_RANGE + 0.1 + MAX_STEP and len(hist) >= 10:
                entry = len(hist)
            if entry is not None and len(hist) - entry in OFFSETS:
                P = attn_last_row(x).numpy()            # (層, T)
                parts = np.stack([P[:, -1], P[:, -5:-1].sum(1), P[:, :5].sum(1), P[:, 5:-5].sum(1)], 1)
                res[len(hist) - entry].append(parts)
                if len(hist) == entry:
                    curves.append(P.mean(0))
                if len(hist) - entry == OFFSETS[-1]:
                    break
        state, done, _ = env.step(pred[0, -1].numpy() * MAX_STEP)

print(f"[{tag}] 最後の層で「今+直前4つ」に向けた割合(残りは昔の時刻)")
for k in OFFSETS:
    parts = np.mean(res[k], axis=0)                     # (層, 4)
    print(f"  円に入って{k:2d}歩後  {parts[-1, 0] + parts[-1, 1]:.3f}  ({len(res[k])}本)")
print("  層ごとの内訳(入った瞬間)  層   今   直前の4つ   最初の5つ   その他")
for l, p in enumerate(np.mean(res[0], axis=0)):
    print(f"                             {l}  {p[0]:.3f}   {p[1]:.3f}       {p[2]:.3f}       {p[3]:.3f}")

# 1つ例を描く(T が中くらいのもの)
c = sorted(curves, key=len)[len(curves) // 2]
fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(np.arange(len(c)), c)
ax.axhline(1 / len(c), color="gray", ls="--", lw=1)
ax.text(0, 1 / len(c), " uniform", va="bottom", fontsize=8, color="gray")
ax.set_xlabel("past step (right = now)")
ax.set_ylabel("attention (mean of layers, heads)")
ax.set_title(f"[{tag}] attention at circle entry (T={len(c)})")
plt.savefig(os.path.join("temp", tag, "attn_entry.png"), dpi=150, bbox_inches="tight")
print(f"  保存:temp/{tag}/attn_entry.png")
