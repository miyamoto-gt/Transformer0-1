import numpy as np
MAX_STEP=0.02
GOAL_DISTANCE=0.02
TRY_STEP=128
HURDLE_RANGE=0.2
class environment:
    def reset(self):
        self.steps=0
        while(1):
            start=np.random.rand(2)
            self.goal=np.random.rand(2)
            self.center=(start+self.goal)/2
            if np.linalg.norm(self.goal-start)>0.6 and all(0.3<=self.center[p] and self.center[p]<=0.7 for p in range(2)):
                self.pos=start
                return self.get_state()

    def get_state(self):
        # 状態:点からゴールまでの差 (2,) と 点から障害物の中心までの差 (2,) をつなげた (4,)
        p_to_go=self.goal-self.pos
        p_to_c=self.center-self.pos
        return np.concatenate((p_to_go,p_to_c))

    def step(self,action):
        # 1. 上限で縮める(*= は呼び出し側の配列を書きかえるので使わない)
        length=np.linalg.norm(action)
        if length>= MAX_STEP:
            gap=MAX_STEP/length
            action=action*gap
        # 2. 位置を更新
        self.pos=self.pos + action
        self.steps=self.steps+1

        # 3. 判定(上から順に見て、最初に当てはまったものを終わった理由にする)
        collided=np.linalg.norm(self.pos-self.center)<=HURDLE_RANGE
        arrived=np.linalg.norm(self.goal-self.pos)<=GOAL_DISTANCE
        if collided:
            reason="衝突"
        elif arrived:
            reason="到着"
        elif self.steps>=TRY_STEP:
            reason="タイムアウト"
        else:
            reason=None
        done=reason is not None
        return self.get_state(),done,reason


if __name__ == "__main__":
    # ゴールに向かってまっすぐ進む行動で step() をくり返す
    np.random.seed(0)
    env=environment()
    state=env.reset()
    print(f"スタート{env.pos}\nゴール{env.goal}\n中心{env.center}")
    print(f"スタートとゴールの距離{np.linalg.norm(env.goal-env.pos):.3f}")
    done=False
    while not done:
        action=state[:2]            # 点からゴールまでの差 = ゴールへまっすぐ向かう行動
        state,done,reason=env.step(action)
    print(f"{env.steps}歩目で終了 理由:{reason}")
    print(f"終わったときの位置{env.pos}")
    print(f"中心までの距離{np.linalg.norm(env.pos-env.center):.3f}")
