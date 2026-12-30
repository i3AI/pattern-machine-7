from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s448',here.parent/'448/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r449.learning import Learner
base=prev.base
names=['Frozen','Neutral','Belief','Evidence','Privileged']
def stream(seed,d):
    r=np.random.default_rng([seed,449])
    law=base.prev.orth(np.random.default_rng([seed,444]))
    novel,a,b=[base.prev.orth(r) for _ in range(3)]
    w,v=np.linalg.eigh(np.eye(8)-d@d);noise=(v*np.sqrt(w))@v.T
    last=r.normal(size=8)
    def block(q):
        nonlocal last
        start=last
        y=r.normal(size=(64,8))@noise
        for i in range(64):y[i]+=last@q@d;last=y[i]
        h=base.inputs(start,y)
        return h[:,1:],y
    def init(q):
        x,y=block(q)
        return base.states(np.column_stack([np.ones(64),x]),y)[0]
    yield init(a),init(b),np.linalg.solve(d,novel@d)
    for j in (3,0,3,1,3,2):
        for k in range(48):
            u,_,v=np.linalg.svd([b@law,a@b,b@a,b@novel][j])
            a,b=b,u@v
            yield block(b)

def run(seed,r):
    d,hat,w=[np.array(r[k]) for k in ('d','hat','weights')]
    seq=stream(seed,d);a,b,op=next(seq)
    models=[Learner(w,hat,a,b,name,op if name=='Privileged' else None) for name in names]
    log=[];examples=[]
    for t,(x,y) in enumerate(seq):
        local=np.linalg.solve(x[:16].T@x[:16]+2*np.eye(8),x[:16].T@y[:16])
        rec=t%48 in (0,16,47)
        if rec:history=[[m.a,m.b] for m in models]
        m,p,maps=zip(*(v.predict(x[:16],y[:16]) for v in models))
        pred=x[32::2]@np.stack([*m,local])
        log.append(np.r_[((pred-y[32::2])**2).mean((1,2)),[u[-1] for u in p[1:]]])
        if rec:examples.append(dict(t=t,history=history,x=x[32],target=y[32],pred=pred[:,0],seen=x[:16],truth=y[:16],alternatives=maps,weights=p))
        for v in models:v.learn(x[16:32],y[16:32])
    log=np.array(log).reshape(6,48,10)
    late=log[:,-16:].mean(1);new=late[::2].mean(0);old=late[1::2]
    checks=[[new[k]<=.85*new[1],new[k]<=.85*new[5],new[k]<=1.30*new[4]+.02,*(old[:,k]<=1.15*old[:,0]+.01)] for k in (2,3)]
    return dict(log=log,late=late,examples=examples,checks=checks,belief=all(checks[0]),evidence=all(checks[1]),
                viable=new[4]<=.80*new[1],gain=new[3]<=.9*new[2])
if __name__=='__main__':
    out=[]
    for r in json.loads((here.parent/'448/results.json').read_text()):
        out.append(dict(seed=r['seed'],**{k:run(r['seed'],r[k]) for k in ['original','unequal']}))
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
