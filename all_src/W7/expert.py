import numpy as np
from env import environment, MAX_STEP, TRY_STEP

AVOID_RANGE=0.3   # 回り込みに切りかえる中心からの距離(半径0.2 + すき間0.1)

def expert_action(state,side):
    # side: "left" = 進む向きから見て障害物の左側を通る、"right" = 右側を通る
    a=state[:2]   # Pos → ゴール
    b=state[2:]   # Pos → 中心
    if np.linalg.norm(b)<=AVOID_RANGE+MAX_STEP and np.dot(a,b)>0:
        # 回り込む:半径0.3の円の上で、1歩ぶん先の点をめがけて進む
        # (接線に進むと距離が少しずつ増えて0.3を超え、ジグザグになるため)
        p=-b                                  # 中心 → Pos
        angle=np.arctan2(p[1],p[0])           # 中心から見た Pos の角度
        delta=MAX_STEP/AVOID_RANGE            # 1歩ぶんの角度(弧の長さ = 半径 × 角度)
        if side=="left":
            angle=angle-delta
        else:
            angle=angle+delta
        target=AVOID_RANGE*np.array([np.cos(angle),np.sin(angle)])   # 中心から見た目標の点
        direction=target-p
    else:
        # ゴールへまっすぐ
        direction=a
    # 向きだけ取り出して 0.02 倍(縮めた後の値を最初から出す)
    return direction/np.linalg.norm(direction)*MAX_STEP

def run_episode(env,side):
    states=[]
    actions=[]
    state=env.reset()
    done=False
    while not done:
        action=expert_action(state,side)
        states.append(state)
        actions.append(action)
        state,done,reason=env.step(action)
    return np.array(states),np.array(actions),reason


def collect(env,side,n):
    # 到着した軌跡だけを n 本集め、後ろにゼロを足して TRY_STEP の長さにそろえる
    states=np.zeros((n,TRY_STEP,4))
    actions=np.zeros((n,TRY_STEP,2))
    lengths=np.zeros(n,dtype=int)
    i=0
    while i<n:
        s,a,reason=run_episode(env,side)
        if reason!="到着":
            continue
        T=len(a)
        states[i,:T]=s
        actions[i,:T]=a
        lengths[i]=T
        i=i+1
    return states,actions,lengths


if __name__ == "__main__":
    # お手本だけで何本も走らせて、終わった理由と歩数を数える
    np.random.seed(0)
    env=environment()
    for side in ["left","right"]:
        reasons={}
        steps=[]
        min_dist=1.0
        max_switch=0
        for _ in range(1000):
            states,actions,reason=run_episode(env,side)
            reasons[reason]=reasons.get(reason,0)+1
            steps.append(len(actions))
            min_dist=min(min_dist,np.linalg.norm(states[:,2:],axis=1).min())
            # 「まっすぐ」と「回り込む」が何回入れかわったか(ジグザグがなければ2回:入る、出る)
            circling=[np.linalg.norm(s[2:])<=AVOID_RANGE+MAX_STEP and np.dot(s[:2],s[2:])>0 for s in states]
            switch=sum(circling[i]!=circling[i+1] for i in range(len(circling)-1))
            max_switch=max(max_switch,switch)
        print(f"{side}: 理由{reasons}")
        print(f"  歩数 最小{min(steps)} 平均{np.mean(steps):.1f} 最大{max(steps)}")
        print(f"  中心にいちばん近づいた距離{min_dist:.3f}")
        print(f"  入れかわった回数の最大{max_switch}")

    # 学習用のデータを保存する(左回り500本、右回り500本)
    np.random.seed(1)
    left=collect(env,"left",500)
    right=collect(env,"right",500)
    np.savez("data/expert_data.npz",
             left_states=left[0],left_actions=left[1],left_lengths=left[2],
             right_states=right[0],right_actions=right[1],right_lengths=right[2])
    print(f"保存:左 {left[0].shape} {left[1].shape} 右 {right[0].shape}")
    print(f"長さ 左 最小{left[2].min()} 最大{left[2].max()}")
