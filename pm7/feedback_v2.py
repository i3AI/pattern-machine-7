"""Online outcome receivers for local forecasts and precision-weighted feedback."""
import numpy as np
from .continuity_v1 import Continuous

def messages(x):
    net=Continuous('align')
    low=np.zeros((len(x),4));high=np.zeros((len(x),2))
    for t in range(1024,len(x),512):
        net.update(x[max(0,t-2048):t])
        segment=x[t:t+512]
        low[t:t+len(segment)]=net.low.read(segment)
        y=net.emit(segment)
        if y is not None:high[t:t+len(segment)]=y
    return low,high

def features(axis,state):
    z=np.column_stack([state,np.ones(len(axis))])
    return (axis[:,:,None]*z[:,None]).reshape(len(z),-1)

def receive(x,axis,noisy,gauge,meter,delay=6):
    # Meter is indexed by arrival time, all returned arrays by probe time.
    n=len(x)
    low,high=messages(x)
    weighted=gauge[:,None]*axis
    history=np.zeros_like(weighted)
    history[16:]=np.lib.stride_tricks.sliding_window_view(weighted[:-1],16,axis=0).mean(2)
    raw=np.zeros((n,64))
    raw[7:]=np.lib.stride_tricks.sliding_window_view(x,8,axis=0).swapaxes(1,2).reshape(-1,64)
    states=[high,low,history,raw]
    prior=np.zeros((n,5))
    far=np.zeros((n,4))
    fused=np.zeros_like(prior)
    weight=np.zeros_like(prior)
    for h,out in [(1,prior),(16,far)]:
        for t in range(2112,n-h,64):
            ix=np.arange(t,min(t+64,n-h))
            past=np.arange(max(2048,t-delay-h-2048),t-delay-h)
            assert (past+h+delay<t).all()
            truth=meter[past+h+delay]
            for j,z in enumerate(states):
                a=features(axis[past+h],z[past])
                w=np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@truth)
                out[ix+h,j]=features(axis[ix+h],z[ix])@w
                if j==0 and h==1:
                    out[ix+h,4]=features(axis[ix+h],z[ix-32])@w
            if h!=1:continue
            old=past[past>=2112]+h
            for mode in (0,1):
                chosen=ix[noisy[ix+h]==mode]+h
                rows=old[noisy[old]==mode]
                if len(rows):
                    p=((out[rows]-meter[rows+delay,None])**2).mean(0).clip(.0001)
                    g=max(.0001,((gauge[rows]-meter[rows+delay])**2).mean())
                    weight[chosen]=g/(g+p)
                else:weight[chosen]=.5
            fused[ix+h]=weight[ix+h]*prior[ix+h]+(1-weight[ix+h])*gauge[ix+h,None]
    return prior,far,fused,weight,states
