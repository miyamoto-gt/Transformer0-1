# temp/<名前>/log.csv を読んで train / val の MSE を描く
# 例: uv run python plot_loss.py left        → temp/left/loss.png
#     uv run python plot_loss.py left mix    → temp/loss_left_mix.png(重ねて比べる)
import os, sys, csv
import matplotlib.pyplot as plt

names = sys.argv[1:] or ["left"]
fig, ax = plt.subplots(figsize=(7, 4))
cmap = plt.get_cmap("tab20")
for i, name in enumerate(names):
    with open(os.path.join("temp", name, "log.csv")) as f:
        rows = list(csv.DictReader(f))
    it = [int(r["iter"]) for r in rows]
    tr = [float(r["train"]) for r in rows]
    va = [float(r["val"]) for r in rows]
    ax.plot(it, va, color=cmap(2 * i), label=f"{name} val")
    ax.plot(it, tr, color=cmap(2 * i + 1), label=f"{name} train")
    ax.annotate(f"{va[-1]:.4f}", (it[-1], va[-1]), textcoords="offset points", xytext=(4, 0), fontsize=8)

ax.axhline(1.0, color="gray", ls=":", lw=1)
ax.text(0, 1.0, " always (0,0) = 1.0", va="bottom", fontsize=8, color="gray")
ax.axhline(0.19, color="gray", ls="--", lw=1)
ax.text(0, 0.19, " my guess = 0.19", va="bottom", fontsize=8, color="gray")
ax.set_yscale("log")
ax.set_xlabel("iter")
ax.set_ylabel("MSE (action / 0.02)")
ax.set_title("W7 policy: train / val MSE")
ax.legend(fontsize=8)
if len(names) == 1:
    out = os.path.join("temp", names[0], "loss.png")
else:
    out = os.path.join("temp", "loss_" + "_".join(names) + ".png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"保存:{out}")
