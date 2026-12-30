import numpy as np
from pm7.integrated.r529.scale import unit
def runloop(k,prefix,args,to_control,to_vision):
    initial,E,bg,q,_,_,change=args
    frames=np.zeros((len(prefix)+2*len(bg),28,28))
    frames[:len(prefix)]=prefix
    reader=unit(frames,1,1,k,0)
    for _ in prefix:next(reader)
    maps=initial.copy();state=np.zeros(784);estimate=np.zeros(784)
    for t,(reference,actual) in enumerate(bg):
        i=len(prefix)+2*t
        frames[i]=reference.reshape(28,28)
        prior=next(reader)[0].flatten()
        base=.8*estimate;v=maps@q[t]
        u=int(np.argmin((base@q[t]+np.r_[v,-v]-.04)**2))
        j=u%8;s=1 if u<8 else -1
        pred=base+s*maps[j]
        state=.8*state+s*change[t]*E[j]
        display=state+actual
        estimate=display-(prior if to_control else reference)
        maps[j]+=.2*(s*(estimate-base)-maps[j])
        frames[i+1]=(display-(pred if to_vision else 0)).reshape(28,28).clip(0,1)
        future=next(reader)[0].flatten()
        yield u,prior,pred,state,display,estimate,frames[i+1].ravel(),future
