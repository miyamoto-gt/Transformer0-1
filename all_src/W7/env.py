import numpy as np
MAX_STEP=0.02
GOAL_DISTANSCE=0.02
TRY_STEP=128
HURDLE_RANGE=0.2
class environment:
    def reset(self):
        while(1):
            start=np.random.rand(2)
            self.goal=np.random.rand(2)
            self.center=(start+self.goal)/2
            if np.linalg.norm(self.goal-start)>0.6 and all(0.3<=self.center[p] and self.center[p]<=0.7 for p in range(2)):
                self.pos=start
                p_to_go=self.goal-self.pos
                p_to_c=self.center-self.pos
                two_length=np.concatenate((p_to_go,p_to_c))
                return two_length
            
    def step(self,action):
        length=np.linalg.norm(action)
        if length>= MAX_STEP:
            gap=MAX_STEP/length
            action=action*gap
        return action

    
if __name__ == "__main__":
    env=environment()
    state=env.reset()
    pos=env.pos
    center=env.center
    goal=env.goal
    contact=False #衝突したか
    if np.linalg.norm(pos - center) <= HURDLE_RANGE:
        contact = True
    print(contact)
    print(state)
    print(state.shape)
    dx,dy=state[0],state[1]
    action=np.array([dx,dy])
    print(action.shape)
    one_step=env.step(action)
    print(action)
    print(one_step)
    print(np.linalg.norm(one_step))