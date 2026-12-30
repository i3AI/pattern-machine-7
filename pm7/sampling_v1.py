"""Sampling options for identical delayed local future updates."""
import numpy as np
from .streaming_v1 import Predictor,training

def scheduled(g,y,start,cut,records,k,mode,seed):
    step=512
    rng=np.random.default_rng(seed)
    learner=Predictor(g.shape[1],y.shape[1],k)
    # Generate each mature block once, in chronological order.
    first=start;out=np.zeros((len(g),2*k));history=[];examples={}
    for stop in range(cut,len(g),step):
        assert first%8==0 and stop%8==0
        for end in range(first,stop-128,4096):
            ids=np.arange(end,min(stop-128,end+4096))
            if mode=='random':
                ids=ids[::8]+rng.integers(0,8,len(ids)//8)
            elif mode=='end':ids=ids[7::8]
            else:assert mode=='every'
            assert ids[-1]+128<stop
            learner.add(*training(g,y,ids))
        first=stop-128
        state=learner.refresh()
        mx,mz,sz,raw,aligned,v,u=state
        if stop==cut:initial=(mx,aligned,u,mz,sz)
        start=stop-64 if stop==cut else stop
        j=slice(start,stop+step)
        out[j]=(g[j]-mx)@np.column_stack([aligned,raw])
        history.append([int(stop),int(learner.n),np.linalg.norm(aligned-initial[1]),np.linalg.norm(raw-initial[1])])
        for t in records:
            if stop<=t<stop+step:
                z=training(g,y,np.array([t]))[1][0]
                obs=(z-mz)/sz
                examples[t]=dict(input=g[t-7:t+1].mean(0)-mx,maps=[aligned,raw],targets=[obs@u,obs@v],bases=[u,v],observed=obs,stop=int(stop))
    return out,initial,history,examples
