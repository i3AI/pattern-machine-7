import numpy as np
def act(T,state,est,E,bg,goals,flip,peer=None,full=False):
    gain=np.ones(8);maps=T.copy()
    for t,q in enumerate(goals):
        if not full:maps=gain[:,None]*T
        base=.8*est;v=maps@q
        u=int(np.argmin((base@q+np.r_[v,-v]-.04)**2))
        j=u%8;s=1 if u<8 else -1
        pred=base+s*maps[j]
        state=.8*state+s*flip[t,j]*E[j]
        display=bg[t,1]+state
        yield u,state,est,pred,display,gain.copy()
        est=display-bg[t,0]
        change=s*(est-base)
        if full:maps[j]+=.2*(change-maps[j])
        else:
            x=np.clip((T[j]@change)/max(T[j]@T[j],1e-12),-1,1)
            use=np.arange(8)==j
            if peer is not None:use|=peer==j
            gain[use]=.5*(gain[use]+x)
