from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r696.unit import Net
import copy
def world(k):
    r=np.random.default_rng([696,k])
    bank=[]
    for s in range(4):
        v=[]
        while len(v)<3:
            x=r.permutation([-1,1]*4)
            if all(abs(x@y)<8 for y in v):v.append(x)
        bank.append(v)
    bank=np.array(bank)
    configs=(np.arange(16)[:,None]>>np.arange(4))%2
    parity=configs.sum(1)%2
    seq=[]
    for _ in range(4):
        u=r.permutation(configs[parity==0])
        if seq and np.array_equal(seq[-1],u[0]):u=u[::-1]
        seq.extend(u)
    seq.extend([np.full(4,2),seq[0],*r.permutation(configs[parity==1])])
    lengths=r.integers(72,121,len(seq));lengths[32]=160
    stage=np.repeat(np.arange(len(seq)),lengths)
    age=np.arange(len(stage))-np.repeat(lengths.cumsum()-lengths,lengths)
    wire=np.array(seq)[stage];idx=np.arange(4)
    i=r.integers(8,size=(len(stage),4,16));j=(i+r.integers(1,8,i.shape))%8
    s=bank[idx,wire]
    pair=np.take_along_axis(s,i,2)*np.take_along_axis(s,j,2)
    x=r.choice([-1,1],i.shape);y=np.where(r.random(i.shape)<.9,1,-1)*x*pair
    G=np.random.default_rng([696,k,3]).normal(size=(32,4));G/=np.linalg.norm(G,axis=1,keepdims=True)
    return i,j,x,y,G,stage,age,wire
def masks(stage,age):
    return [part&interval for part in [stage==33,stage>=34] for interval in (age<2,(age>=2)&(age<16),age>=16)]
def run(k):
    i,j,x,y,G,stage,age,wire=world(k)
    net=Net(k);H=[];cases=[];log=[];worst=-1
    for t,a in enumerate(stage):
        train=a<33
        if t>=2:
            z=t-2
            net.check(i[z,:,:4],j[z,:,:4],x[z,:,:4]*y[z,:,:4],wire[z],train)
        V,choices=net.choose(wire[t],train)
        log.append(choices)
        if train:continue
        p=V[:,np.arange(4)[:,None],i[t]]*V[:,np.arange(4)[:,None],j[t]]*x[t]
        score=G@y[t];act=np.where(G@p>=0,1,-1)
        regret=abs(score)-act*score
        H.append(np.stack([((p-y[t])**2).mean((1,2))/4,regret.mean((1,2))]))
        def sample(g,l):
            return dict(t=t,g=int(g),l=int(l),i=i[t,:,l],j=j[t,:,l],x=x[t,:,l],y=y[t,:,l],V=V.copy(),p=(p[:,:,l]+1)/2,goal=G[g],act=act[:,g,l],loss=regret[:,g,l])
        if a in (33,34) and age[t] in (0,32):cases.append(sample(0,0))
        if regret[0].max()>worst:worst=regret[0].max();bad=sample(*np.unravel_index(regret[0].argmax(),(32,16)))
    H=np.stack(H);cost=np.vstack([H[m[stage>=33]].mean(0) for m in masks(stage,age)])
    return dict(k=k,data=cases+[bad],cost=cost,win=cost[:,0]<cost[:,3],choices=np.stack(log)[stage>=33],wire=wire[stage>=33],used=net.used,first=int(np.where(stage>=33)[0][0])),H
def stats(rows):
    idx=np.random.default_rng([696,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.concatenate(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

