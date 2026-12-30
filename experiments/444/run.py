from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s439',here.parent/'439/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r444.memory import Fit,Bank,design
from pm7.integrated.r438.response import states
from pm7.integrated.r434.network import inputs
def world(seed):
    r=np.random.default_rng([seed,444])
    law,a,b=[prev.orth(r) for _ in range(3)]
    last=r.normal(size=8)
    def block(q):
        nonlocal last
        start=last
        y=r.normal(size=(64,8))*np.sqrt(.19)
        for i in range(64):y[i]+=.9*(last@q);last=y[i]
        h=inputs(start,y)
        return h[:,1:],y,states(h,y)[0]
    s=block(a)[2];t=block(b)[2]
    previous=-1
    for cycle in range(4):
        order=r.permutation(3)
        while order[0]==previous:order=r.permutation(3)
        for i,j in enumerate(order):
            n=int(r.integers(36,57))
            for k in range(n):
                u,_,v=np.linalg.svd([b@law,a@b,b@a][j])
                a,b=b,u@v
                x,y,z=block(b)
                yield cycle*3+i,int(j),k,n,x,y,s,t,z,law
                s,t=t,z
            previous=j

def run(seed):
    bank=Bank();labels=[Fit() for _ in range(3)]
    log=[];examples=[];admit=[]
    for i,j,k,n,x,y,a,b,z,law in world(seed):
        h=design(a,b)
        p,stored,g=bank.predict(h)
        known=[b@law,a@b/.9,b@a/.9][j]
        maps=np.stack([*p,(h@labels[j].w).reshape(8,8),known,np.zeros((8,8))])
        out=x@maps
        losses=((out-y)**2).mean((1,2))
        best=((x@stored[1:]-y)**2).mean((1,2)).min() if len(stored)>1 else losses[1]
        if k in (0,1,n-1):
            examples.append(dict(i=i,j=j,k=k,x=x[0],target=y[0],a=a,b=b,maps=maps,out=out[:,0],weights=g,stored=stored))
        accepted=bank.learn(h,x,y,z,stored)
        if accepted:admit.append([i,j,k])
        labels[j].update(h.T@h,h.T@z.ravel())
        log.append([i,j,k,n,*losses,best,len(bank.saved),int(accepted)])
    l=np.array(log)
    late=np.stack([l[(l[:,1]==j)&(l[:,2]>=l[:,3]-8),4:11].mean(0) for j in range(3)])
    early=l[(l[:,0]>=3)&(l[:,2]>=1)&(l[:,2]<=3),4:11].mean(0)
    checks=[*(late[:,2]<=1.30*late[:,3]+.02),early[2]<=1.50*early[3]+.02,early[2]<=.80*early[0],early[2]<=.80*early[1]]
    return dict(seed=seed,log=log,examples=examples,admit=admit,late=late,early=early,checks=checks,viable=bool(max(late[:,3])<.40),passes=all(checks))
if __name__=='__main__':
    out=[run(seed) for seed in range(43200,43220)]
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
