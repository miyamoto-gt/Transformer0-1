import numpy as np
MAX_STEP=0.02
GOAL_DISTANSCE=0.02
TRY_STEP=128
HURDLE_RANGE=0.2

def reset():
    while(1):
        start=np.random.rand(2)
        goal=np.random.rand(2)
        center=(start+goal)/2
        if np.linalg.norm(goal-start)>0.6 and all(0.3<=center[p] and center[p]<=0.7 for p in range(2)):
            pos=start
            p_to_go=goal-pos
            p_to_c=center-pos
            return start,goal,center,pos,p_to_go,p_to_c

start,goal,center,pos,p_to_go,p_to_c=reset()
contact=False #衝突したか
if np.linalg.norm(pos - center) <= HURDLE_RANGE:
    contact = True
print(contact)
print(pos.shape)
print((pos + np.array([0.02, 0.0])).shape)