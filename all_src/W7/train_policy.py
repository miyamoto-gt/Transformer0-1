import argparse, os
import numpy as np
import torch
from policy_model import PolicyMini
from env import MAX_STEP

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="left", help="left = 左回りだけ / right = 右回りだけ / mix = 左右半々")
ap.add_argument("--block_size", type=int, default=128, help="128 = 過去を全部見る / 1 = いまの状態だけ")
ap.add_argument("--iters", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0, help="学習の乱数の種(データの分け方は変えない)")
args = ap.parse_args()

# 保存先:temp/<名前>/ (block_size が 128 以外なら名前に付ける 例: mix_bs1)
tag = args.data if args.block_size == 128 else f"{args.data}_bs{args.block_size}"
if args.iters != 2000:
    tag += f"_it{args.iters}"
if args.seed != 0:
    tag += f"_s{args.seed}"
out_dir = os.path.join("temp", tag)
os.makedirs(out_dir, exist_ok=True)

torch.manual_seed(args.seed)
np.random.seed(0)

# ---- データ ----
d = np.load("data/expert_data.npz")
if args.data in ("left", "right"):
    S, A, L = d[f"{args.data}_states"], d[f"{args.data}_actions"], d[f"{args.data}_lengths"]
else:
    # mix:合計本数を左だけのときと同じ500本にそろえる(250 + 250)
    # mixall:データを倍にする(500 + 500)
    k = 500 if args.data == "mixall" else 250
    S = np.concatenate([d["left_states"][:k], d["right_states"][:k]])
    A = np.concatenate([d["left_actions"][:k], d["right_actions"][:k]])
    L = np.concatenate([d["left_lengths"][:k], d["right_lengths"][:k]])

# 本物の時刻だけ 1、詰め物は 0
M = (np.arange(S.shape[1])[None, :] < L[:, None]).astype(np.float32)

# 学習用と検証用に分ける(軌跡単位で分ける)
idx = np.random.permutation(len(S))
n_val = len(S) // 10
val_i, tr_i = idx[:n_val], idx[n_val:]

# 標準化:平均と標準偏差は「学習用の本物の時刻」だけから計算する(W5 のリーク対策)
real = S[tr_i][M[tr_i] == 1]                                  # (本物の時刻の数, 4)
mean, std = real.mean(axis=0), real.std(axis=0)
S = (S - mean) / std * M[..., None]                           # 詰め物はゼロのまま
A = A / MAX_STEP                                              # 行動は 0.02 で割って大きさ約1に

def to_t(x): return torch.tensor(x, dtype=torch.float32)
S, A, M = to_t(S), to_t(A), to_t(M)

if args.block_size == 1:
    # いまの状態だけを見るモデル:本物の時刻をばらばらにして (N,1,4) にする
    def flat(i):
        keep = M[i] == 1
        return S[i][keep][:, None, :], A[i][keep][:, None, :], torch.ones(int(keep.sum()), 1)
    tr, va = flat(tr_i), flat(val_i)
elif args.block_size < S.shape[1]:
    # 過去を L 歩だけ見るモデル:各軌跡の本物の時刻 s から長さ L の窓を切り出す
    # (ロールアウトで history[-L:] を入れるのと同じ形。窓が軌跡の終わりをはみ出したら mask=0)
    L_ = args.block_size
    pad = lambda X: torch.cat([X, torch.zeros(X.shape[0], L_, *X.shape[2:])], dim=1)
    Sp, Ap, Mp = pad(S), pad(A), pad(M)
    def windows(idx):
        ws, wa, wm = [], [], []
        for i in idx:
            for st in range(int(M[i].sum())):
                ws.append(Sp[i, st:st + L_]); wa.append(Ap[i, st:st + L_]); wm.append(Mp[i, st:st + L_])
        return torch.stack(ws), torch.stack(wa), torch.stack(wm)
    tr, va = windows(tr_i), windows(val_i)
else:
    tr = (S[tr_i], A[tr_i], M[tr_i])
    va = (S[val_i], A[val_i], M[val_i])

# ---- 学習 ----
model = PolicyMini(block_size=args.block_size)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
if args.block_size == 1:
    B = 32 * 64
elif args.block_size < S.shape[1]:
    B = 32 * 128 // args.block_size      # 1回に見る時刻の数を block 128 とそろえる
else:
    B = 32

log = []
for it in range(args.iters + 1):
    bi = torch.randint(len(tr[0]), (B,))
    _, loss = model(tr[0][bi], tr[1][bi], tr[2][bi])
    opt.zero_grad()
    loss.backward()
    opt.step()
    if it % 50 == 0:
        with torch.no_grad():
            _, vloss = model(*va)
        log.append((it, loss.item(), vloss.item()))
        if it % 200 == 0:
            print(f"iter {it:5d}  train {loss.item():.4f}  val {vloss.item():.4f}")

# 損失の記録を CSV に残す(plot_loss.py で描く)
log_path = os.path.join(out_dir, "log.csv")
with open(log_path, "w") as f:
    f.write("iter,train,val\n")
    for it, t, v in log:
        f.write(f"{it},{t},{v}\n")

torch.save({"model": model.state_dict(), "mean": mean, "std": std,
            "block_size": args.block_size}, os.path.join(out_dir, "ckpt.pt"))
print(f"保存:{out_dir}/ckpt.pt, log.csv")
