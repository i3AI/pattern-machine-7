import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r808.unit import *
from itertools import permutations
def stream(k,n):
    r=np.random.default_rng([806,k,n]);p=np.array(list(permutations(range(4))))
    group=np.stack([r.permutation(np.repeat(np.arange(4),n//4)) for _ in range(2)])
    rules=p[r.random((2,n,24)).argsort(2)[:,:,:2]]
    configs=np.array([[(i>>j)&1 for j in range(4)] for i in range(16)])
    def sample(c,m):
        x=r.choice([-1.,1.],size=(m,2,n,4,4))
        if m==2:x[1]=2*np.eye(4)[r.integers(4,size=(2,n,4))]
        perm=rules[np.arange(m)[:,None],np.arange(n),c[group[:m]]]
        y=np.take_along_axis(x,perm[:,None,:,None],-1)+r.normal(0,.15,x.shape)
        return x,y
    X,Y=map(np.stack,zip(*(sample(c,2) for c in configs[configs.sum(1)==2] for _ in range(32))))
    def train(m):
        for _ in range(256*m):yield sample(configs[configs.sum(1)!=2][r.integers(10)],m)
    return X,Y,train,group,rules
def extra(k,group,rules):
    r=np.random.default_rng([807,k])
    masks=((r.choice(16,2,replace=False)[:,None]>>np.arange(4))&1)
    state=r.integers(2)
    for i in range(5120):
        switch=r.random()<.04
        state^=int(switch)
        c=r.integers(2,size=4)
        z=np.stack([c[group[0]],(c^masks[state])[group[1]]])
        x=r.choice([-1.,1.],size=(2,2,4,4,4))
        x[1]=2*np.eye(4)[r.integers(4,size=(2,4,4))]
        p=rules[np.arange(2)[:,None],np.arange(4),z]
        y=np.take_along_axis(x,p[:,None,:,None],-1)+r.normal(0,.15,x.shape)
        yield x,y,switch
def run(k):
    X,Y,train,g,rules=stream(k,4)
    u=Unit(4,np.random.default_rng([806,k,4,1]))
    old=np.load(here.parent/f'806/out{k}_4.npy')
    idx=0
    for m in (1,2):
        for x,y in train(m):u.observe(x,y)
        for s,t in ([(0,0)] if m==1 else [(0,0),(0,1),(1,0)]):
            assert np.array_equal(u.predict(s,t,X[:,s,0],Y[:,s,0],X[:,t,1]),old[idx]);idx+=1
    b=Bridge(u,np.random.default_rng([807,k,1]))
    saved=np.load(here.parent/f'807/pred{k}.npy')
    f=Feedback(b);r=np.random.default_rng([808,k])
    outputs=[];selection=[];evidence=[];flags=[];values=[];truth=[];queries=[];logs=[]
    for i,(x,y,sw) in enumerate(extra(k,g,rules)):
        if i>=2048:
            out,v,m=b.forecast(x[0,0],y[0,0],x[1,1])
            if i<3072:assert np.array_equal(saved[i-2048],out)
            else:
                t=r.integers(4);s=f.choose(t,r)
                def read(j):
                    mask=(np.arange(4)==j)[:,None,None]
                    return x[1,0]*mask,y[1,0]*mask
                Q=x[1,1,t]
                O,E=f.decide(t,s,v,m[0],Q,read)
                assert np.allclose(out[0,t],O[1])
                e=b.message(1,x[1,0],y[1,0])-m[0]
                logs.append(np.r_[v,m[0],e,t,s])
                if i>=4096:
                    outputs.append(O);selection.append(s);flags.append(sw);values.append(t)
                    evidence.append(E);truth.append(y[1,1,t]);queries.append((x[0,0],y[0,0],x[1,0],y[1,0],Q))
                f.update(v,m[0],x[1,0],y[1,0])
        b.observe(x,y)
        if i%8==7:b.update()
    P=np.stack(outputs);T=np.stack(truth);flags=np.array(flags)
    reg=T[:,:,0].max(1)[:,None]-np.take_along_axis(T[:,:,0],P[:,:,:,0].argmax(2),1)
    err=((P-T[:,None])**2).mean((2,3))
    data=[];cost=[]
    def ex(i):
        x,y,a,b,q=queries[i]
        return dict(i=i,t=values[i],source=selection[i],x=x,y=y,a=a,b=b,q=q,truth=T[i],pred=P[i],e=evidence[i],messages=logs[1024+i][:8])
    for mask in [np.ones_like(flags),flags,~flags]:
        z=np.flatnonzero(mask)
        for V in [reg,err]:
            data.append([ex(z[0]),ex(z[V[z,0].argmax()])]);cost.append(V[z].mean(0))
    for name,arr in [('out',P),('log',logs),('flags',flags),('e',evidence)]:np.save(here/f'{name}{k}.npy',arr)
    cost=np.stack(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([808,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
