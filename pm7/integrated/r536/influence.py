import numpy as np
from pm7.integrated.r529.scale import unit,patches

def forecast(y,k):
    for t,(f,c,B) in enumerate(unit(y,1,1,k,0)):
        if t%4==0:
            h=f
            if c is not None:
                for _ in range(2):
                    h=(patches(h[None])[0]*B[c]).sum(1).reshape(28,28).clip(0,1)
            yield t,np.stack([f,h])
        else:yield t,f

def learn(y,k,keys,signs,shuffled,span=192):
    sums=np.zeros((4,2,8,28,28));count=np.zeros((4,8))
    fresh=(f for i in range(0,len(y),span) for t,f in forecast(y[i:i+span],k))
    for (t,f),g in zip(forecast(y,k),fresh):
        if t%span==0:
            count[3]=0;sums[3]=0
        if t%4==0:
            j=t//4;b=keys[j];a=signs[j]
            if t%span==0 and t:
                yield t,sums/np.maximum(count[:,None,:,None,None],1),f,g
            prior,reset=f,g
        elif t%4 in (1,3):
            i=t%4//2
            sums[:,i,b]+=np.stack([a*(y[t]-prior[i]),a*(y[t]-y[t-t%4]),shuffled[j]*(y[t]-prior[i]),a*(y[t]-reset[i])])
            if i:count[:,b]+=1
            if t<len(y)-1:yield t,None,f,g

def choose(maps,goals):
    scores=maps.reshape(len(maps),8,-1)@goals.reshape(len(goals),-1).T
    idx=np.argsort(-abs(scores),axis=1,kind='stable')[:,:2]
    return np.sum(np.eye(8)[idx]*np.where(np.take_along_axis(scores,idx,axis=1)>=0,1,-1)[...,None],axis=1)

