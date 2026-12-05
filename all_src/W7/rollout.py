# 学習したモデル自身に行動させ(ロールアウト)、お手本と比べる
# 例: uv run python rollout.py left
import os, sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from env import environment, MAX_STEP, TRY_STEP, HURDLE_RANGE
from expert import expert_action
from policy_model import PolicyMini

tag = sys.argv[1] if len(sys.argv) > 1 else "left"
side = "right" if tag.startswith("right") else "left"   # 比べるお手本の向き(mix は左と比べる)
N = 200
out_dir = os.path.join("temp", tag)

ck = torch.load(os.path.join(out_dir, "ckpt.pt"), weights_only=False)
model = PolicyMini(block_size=ck["block_size"])
model.load_state_dict(ck["model"])
model.eval()
mean, std, bs = ck["mean"], ck["std"], ck["block_size"]

def run(env, policy):
    # 1エピソード走らせて、位置の列・終わった理由・障害物の近くでの1歩の大きさを返す
    state = env.get_state()
    history = []
    poses = [env.pos.copy()]
    near_sizes = []
    done = False
    while not done:
        history.append((state - mean) / std)
        if policy == "model":
            x = torch.tensor(np.array(history[-bs:]), dtype=torch.float32)[None]   # (1, T, 4)
            with torch.no_grad():
                pred, _ = model(x)
            action = pred[0, -1].numpy() * MAX_STEP     # いちばん新しい時刻の出力だけ使う
        else:
            action = expert_action(state, side)
        if np.linalg.norm(env.pos - env.center) <= HURDLE_RANGE + 0.15:
            near_sizes.append(np.linalg.norm(action) / MAX_STEP)   # 縮める前の大きさ(1 = 0.02)
        state, done, reason = env.step(action)
        poses.append(env.pos.copy())
    return np.array(poses), reason, near_sizes

np.random.seed(123)   # 学習データ(seed 1)とは別の配置
env = environment()
reasons = {}
devs = np.full((N, TRY_STEP + 1), np.nan)
near_all = []
examples = []
for n in range(N):
    env.reset()
    start, goal, center = env.pos.copy(), env.goal.copy(), env.center.copy()
    # お手本
    exp_pos, _, _ = run(env, "expert")
    # 同じ配置でモデル
    env.pos, env.goal, env.center, env.steps = start.copy(), goal, center, 0
    mod_pos, reason, near = run(env, "model")
    reasons[reason] = reasons.get(reason, 0) + 1
    near_all += near
    # 時刻 t ごとの、お手本の位置とのずれ(お手本が先に着いたら、お手本はゴールで止まっているとみなす)
    for t in range(len(mod_pos)):
        e = exp_pos[min(t, len(exp_pos) - 1)]
        devs[n, t] = np.linalg.norm(mod_pos[t] - e)
    if n < 6:
        examples.append((start, goal, center, exp_pos, mod_pos, reason))

print(f"[{tag}] {N}本のロールアウト")
for k in ["到着", "衝突", "タイムアウト"]:
    print(f"  {k}: {reasons.get(k, 0)}本 ({reasons.get(k, 0) / N * 100:.1f}%)")
mdev = np.nanmean(devs, axis=0)
for t in [0, 10, 20, 30, 40, 50, 60]:
    print(f"  t={t:3d} お手本とのずれ(平均) {mdev[t]:.4f}")
print(f"  障害物の近くでの1歩の大きさ(1 = 0.02) 平均 {np.mean(near_all):.3f}")

# ずれのグラフ
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(np.arange(TRY_STEP + 1), mdev)
ax.set_xlabel("step t")
ax.set_ylabel("distance to expert position")
ax.set_title(f"[{tag}] model vs expert (mean of {N})")
plt.savefig(os.path.join(out_dir, "rollout_dev.png"), dpi=150, bbox_inches="tight")

# 軌跡の例
fig, axes = plt.subplots(2, 3, figsize=(12, 8))
for ax, (s, g, c, ep, mp, r) in zip(axes.flat, examples):
    ax.add_patch(plt.Circle(c, HURDLE_RANGE, color="gray", alpha=0.4))
    ax.add_patch(plt.Circle(c, HURDLE_RANGE + 0.1, color="gray", fill=False, ls=":"))
    ax.plot(ep[:, 0], ep[:, 1], color="tab:blue", label="expert")
    ax.plot(mp[:, 0], mp[:, 1], color="tab:orange", label="model")
    ax.plot(*s, "ko"); ax.plot(*g, "r*", ms=12)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_title({"到着": "goal", "衝突": "collision", "タイムアウト": "timeout"}[r])
axes.flat[0].legend(fontsize=8)
plt.savefig(os.path.join(out_dir, "rollout_paths.png"), dpi=150, bbox_inches="tight")
print(f"  保存:{out_dir}/rollout_dev.png, rollout_paths.png")
