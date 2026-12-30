import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r806.unit import *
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
    return X,Y,train
def run(k):
    data=[];cost=[]
    for n in (4,16):
        X,Y,train=stream(k,n)
        u=Unit(n,np.random.default_rng([806,k,n,1]))
        outputs=[]
        for m in (1,2):
            for x,y in train(m):u.observe(x,y)
            assert u.stats[0].count==(256 if m==1 else 768)
            for s,t in ([(0,0)] if m==1 else [(0,0),(0,1),(1,0)]):
                x,y=X[:,s,0],Y[:,s,0];q,z=X[:,t,1],Y[:,t,1]
                out=u.predict(s,t,x,y,q);outputs.append(out)
                loss=((out-z[:,None])**2).mean((2,3,4));cost.append(loss.mean(0))
                def ex(i):
                    j=((out[i,0]-z[i])**2).mean((1,2)).argmax()
                    return dict(i=i,j=j,x=x[i],y=y[i],q=q[i,j],truth=z[i,j],pred=out[i,:,j])
                data.append([ex(0),ex(loss[:,0].argmax())])
        np.save(here/f'out{k}_{n}.npy',np.stack(outputs))
    cost=np.stack(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([806,1]).integers(0,12,(50000,12))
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
