"""Shared patch forecasts on unsegmented brightness strips."""
from pathlib import Path
import json
import numpy as np

def clips(rng,n,kind):
    if kind=='far':
        data=[]
        while len(data)<n:
            start=rng.integers(32,size=2)
            velocity=rng.choice([-1,1],2)
            p=(start[None,:]+np.arange(5)[:,None]*velocity)%32
            if np.min(np.abs((p[:,0]-p[:,1]+16)%32-16))>=8:data.append(p)
        return np.array(data)
    a=np.repeat(np.arange(32),4)
    return (np.stack([a,a+(8 if kind=='meet' else 9)],1)[:,None,:]+np.arange(5)[None,:,None]*[1,-1])%32

def render(rng,p,levels):
    f=(np.arange(32)==p[...,None])*rng.choice(levels,p.shape)[...,None]
    return f.max(2)

def patches(x,r):
    ids=(np.arange(32)[:,None]+np.arange(-r,r+1))%32
    return x[:,:,ids].transpose(0,2,1,3).reshape(-1,4*r+2)

def init(rng,r,h):
    d=4*r+2
    return [rng.normal(0,np.sqrt(2/d),(d,h)),np.zeros(h),rng.normal(0,1/np.sqrt(h),(h,1)),np.zeros(1)]

def forward(p,x):
    h=np.maximum(x@p[0]+p[1],0)
    return h,1/(1+np.exp(-np.clip(h@p[2]+p[3],-60,60)))

def train(p,r,frames,t):
    m,v=[[np.zeros_like(z) for z in p] for _ in range(2)]
    for step,batch in enumerate(np.split(frames,len(frames)//8),1):
        x=patches(batch[:,:2],r)
        y=(batch[:,t]>0).reshape(-1,1)
        h,q=forward(p,x)
        de=(q-y)/len(y)
        dh=(de@p[2].T)*(h>0)
        for j,g in enumerate([x.T@dh,dh.sum(0),h.T@de,de.sum(0)]):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            p[j]-=.01*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1e-8)

def run(seed):
    rng=np.random.default_rng(seed)
    data=render(rng,clips(rng,2048,'far'),[.6,1.])
    p=init(rng,2,16)
    initial=[v.copy() for v in p]
    direct=init(rng,6,16)
    wide=init(rng,6,32)
    train(p,2,data,2)
    train(direct,6,data,4)
    train(wide,6,data,4)
    def test(kind):
        f=render(rng,clips(rng,128,kind),[.75,.9])
        y=(f>0).astype(float)
        if kind=='meet':assert (y[:,4].sum(1)==1).all() and (y[:,:4].sum(2)==2).all()
        else:assert (y.sum(2)==2).all()
        def score(weights,r,x,t):
            q=forward(weights,patches(x,r))[1].reshape(-1,32)
            hit=(q>=.5)==y[:,t]
            demo=[0,17,59,103]
            return dict(acc=hit.all(1).mean(),error=np.abs(q-y[:,t]).mean(),
                 input=x[demo].tolist(),output=q[demo].tolist(),actual=y[demo,t].astype(int).tolist()),(q>=.5).astype(float)
        results={}
        for prefix,weights in [('local',p),('random',initial)]:
            x=f[:,:2]
            for t in (2,3,4):
                results[prefix+str(t)],z=score(weights,2,x,t)
                x=np.stack([x[:,1],z],1)
        for label,weights,r,x in [('oracle',p,2,y[:,2:4]),('direct',direct,6,f[:,:2]),('wide',wide,6,f[:,:2])]:
            results[label]=score(weights,r,x,4)[0]
        return results
    return dict(seed=seed,**{k:test(k) for k in ['far','meet','miss']})
if __name__=='__main__':
    (Path(__file__).parent/'results.json').write_text(json.dumps([run(i) for i in range(580,600)],separators=(',',':'))+'\n')
