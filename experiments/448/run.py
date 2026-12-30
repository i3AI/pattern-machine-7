from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s447',here.parent/'447/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r448.geometry import Geometry,Path
base=prev.old.prev
names=['Local','Open','Loop','Size','Geometry','Exact','Separate','Full']

def world(seed,d):
    r=np.random.default_rng([seed,444])
    law,a,b=[base.prev.orth(r) for _ in range(3)]
    last=r.normal(size=8)
    w,u=np.linalg.eigh(np.eye(8)-d@d)
    noise=(u*np.sqrt(w))@u.T
    def block(q):
        nonlocal last
        start=last
        y=r.normal(size=(64,8))@noise
        for i in range(64):y[i]+=last@q@d;last=y[i]
        h=base.inputs(start,y)
        return h[:,1:],y,base.states(h,y)[0]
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

def evaluate(l):
    avg=l[:,4:].mean(0)
    late=np.stack([l[(l[:,1]==j)&(l[:,2]>=l[:,3]-8),4:].mean(0) for j in range(3)])
    checks=[[avg[k]<=.85*avg[0],avg[k]<=.90*avg[1],avg[k]<=1.25*avg[7]+.02,*(late[:,k]<=1.10*late[:,0])] for k in (3,4,5,6)]
    return dict(avg=avg,late=late,checks=checks,passed=[all(t) for t in checks],viable=avg[7]<=.8*avg[0],
                directional=avg[4]<=.9*avg[3],recursive=avg[4]<=.9*avg[6])

def run(r,changed):
    seed=r['seed']
    u=base.prev.orth(np.random.default_rng([seed,448]))
    d=(u*np.linspace(.58,.98,8))@u.T if changed else .9*np.eye(8)
    bank=prev.old.Continual(True);geo=Geometry();log=[];examples=[];delta=0.
    stream=world(seed,d) if changed else base.world(seed)
    for i,j,k,n,x,y,a,b,z,_ in stream:
        if i<6:
            h=base.design(a,b)
            _,m,_=bank.predict(h)
            bank.learn(h,x,y,z,m);geo.observe(x,y)
            continue
        if not log:
            weights=np.stack(bank.saved);hat=geo.estimate()
            paths=[Path(weights,a,b,d if name=='Exact' else hat,name) for name in names[1:-1]]
        X=x[:16];Y=y[:16]
        local=np.linalg.solve(X.T@X+2*np.eye(8),X.T@Y)
        out,trace=zip(*(p.step(X,Y,local) for p in [*paths,Path(weights,a,b,hat,'Loop')]))
        maps=np.stack([local,*out]);pred=x[32::2]@maps
        loss=((pred-y[32::2])**2).mean((1,2))
        if not changed:delta=max(delta,abs(loss[[0,1,2,5,7]]-r['log'][len(log)][4:9]).max())
        log.append([i,j,k,n,*loss])
        if k in (0,n//2,n-1):
            examples.append(dict(i=i,j=j,k=k,x=x[32],target=y[32],seen=X,truth=Y,pred=pred[:,0],maps=maps,trace=trace))
    assert delta<1e-8
    l=np.array(log)
    return dict(log=l,weights=weights,d=d,hat=hat,error=np.linalg.norm(hat@hat-d@d)/np.linalg.norm(d@d),delta=delta,
                examples=examples,**evaluate(l))
if __name__=='__main__':
    rows=[]
    for r in json.loads((here.parent/'447/results.json').read_text()):
        a=run(r,False);b=run(r,True)
        rows.append(dict(seed=r['seed'],original=a,unequal=b))
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
