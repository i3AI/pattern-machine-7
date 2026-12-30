import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r807.unit import *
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
    for i in range(3072):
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
    pred=[];msgs=[];flags=[];targets=[];inputs=[];context=[]
    for i,(x,y,sw) in enumerate(extra(k,g,rules)):
        if i>=2048:
            out,v,m=b.forecast(x[0,0],y[0,0],x[1,1])
            pred.append(out);msgs.append(np.vstack([v,m]));flags.append(sw)
            targets.append(y[1,1]);inputs.append((x[0,0],y[0,0],x[1,1]))
            context.append(np.stack([b.history[-4:],b.history[-36:-32]]))
        b.observe(x,y)
        if i%8==7:b.update()
    exit_test=u.predict(0,0,X[:,0,0],Y[:,0,0],X[:,0,1])[:,0]
    keep=np.square(np.stack([old[1,:,0],exit_test])-Y[:,0,1]).mean((1,2,3,4))
    pred=np.stack(pred);flags=np.array(flags);targets=np.stack(targets)
    vals=((pred-targets[:,None])**2).mean((2,3,4))
    data=[];cost=[]
    def ex(i):
        j=vals[i,0];h=((pred[i,0]-targets[i])**2).mean((1,2)).argmax()
        x,y,q=inputs[i]
        return dict(i=i,j=h,x=x,y=y,q=q[h],truth=targets[i,h],pred=pred[i,:,h],history=context[i],messages=msgs[i],switch=flags[i])
    for mask in [np.ones_like(flags),flags,~flags]:
        z=np.flatnonzero(mask)
        data.append([ex(z[0]),ex(z[vals[z,0].argmax()])]);cost.append(vals[z].mean(0))
    for f,w in [('pred',pred),('messages',msgs),('exit',exit_test),('flags',flags)]:np.save(here/f'{f}{k}.npy',w)
    cost=np.stack(cost)
    return dict(k=k,data=data,cost=cost,keep=keep,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([807,1]).integers(0,12,(50000,12))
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
