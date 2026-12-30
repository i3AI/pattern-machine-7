import numpy as np
from pm7.integrated.r529.scale import unit
NAMES=['Live','Fixed','Local','Explore','Random','Idle','Known']
def play(initial,effects,background,goals,random,explore,changes):
    maps=np.repeat(initial[None],4,0);maps[2]=0
    state=np.zeros((7,784));estimate=state.copy()
    for n,q in enumerate(goals):
        E=effects*changes[n]
        base=.8*estimate;base[6]=.8*state[6]
        proj=maps@q
        scored=base@q
        actions=np.zeros(7,int)
        actions[:4]=np.argmin((scored[:4,None]+np.column_stack([proj,-proj])-.04)**2,1)
        actions[4]=random[n];actions[5]=16
        if explore[n]:actions[3]=random[n]
        actions[6]=np.argmin((scored[6]+np.r_[E@q,-(E@q)]-.04)**2)
        idx=actions%8;sign=np.where(actions==16,0,np.where(actions<8,1,-1))[:,None]
        pred=base.copy()
        pred[:4]+=sign[:4]*maps[np.arange(4),idx[:4]]
        state=.8*state+sign*E[idx]
        pred[6]=state[6]
        previous=estimate
        display=background[n,1]+state
        estimate=display-background[n,0]
        yield n,actions,state,previous,pred,display
        for j in [0,2,3]:
            maps[j,idx[j]]+=.2*(sign[j]*(estimate[j]-base[j])-maps[j,idx[j]])
def streams(prefix,bg,display,pred,k):
    idx=np.where(np.arange(len(bg))%12!=11)[0]
    out=[];views=[]
    for field in [display-pred,display,bg[:,1]]:
        x=bg.copy();x[:,1]=field
        z=np.concatenate([prefix,x.reshape(-1,28,28).clip(0,1)])
        out.append(np.array([f for f,_,_ in unit(z,1,1,k,0)])[len(prefix)+1::2][idx])
        views.append(x[idx].reshape(-1,2,28,28).clip(0,1))
    return idx,np.stack(views,1),np.stack(out,1),bg[idx+1,0].reshape(-1,28,28)

