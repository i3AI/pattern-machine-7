import numpy as np
def act(initial,E,bg,goals,reverse,mode):
    local=initial.copy();state=np.zeros(784);estimate=np.zeros_like(state)
    d=(initial**2).sum(1);num=d.copy()
    g=h=d.mean();difference=0.
    for t,q in enumerate(goals):
        scalar=np.clip(g/max(h,1e-12),-1,1)
        separate=np.clip(num/np.maximum(d,1e-12),-1,1)
        common=scalar*initial
        source=(int(difference<0) if mode==0 else mode-1)
        use=[local,common,separate[:,None]*initial][source]
        base=.8*estimate;v=use@q
        u=int(np.argmin((base@q+np.r_[v,-v]-.04)**2))
        j=u%8;s=1 if u<8 else -1
        forecast=base+s*use[j]
        state=.8*state+s*reverse[t,j]*E[j]
        display=bg[t,1]+state
        yield t,u,state,source,scalar,estimate,forecast,display,difference
        estimate=display-bg[t,0]
        actual=s*(estimate-base)
        difference=.8*difference+((common[j]-actual)**2-(local[j]-actual)**2).mean()
        hit=actual@initial[j];amount=initial[j]@initial[j]
        g=.8*g+hit;h=.8*h+amount
        num[j]=.8*num[j]+hit;d[j]=.8*d[j]+amount
        local[j]+=.2*(actual-local[j])
