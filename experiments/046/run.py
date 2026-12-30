import importlib.util,json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'043/run.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
P=m.P
def run(seed):
    rng=np.random.default_rng(seed)
    g,h=map(int,rng.permutation(3)[:2])
    t=np.r_[m.rule(rng),m.rule(rng)]
    u=np.r_[m.rule(rng),m.rule(rng)]
    while np.array_equal(t,u):u=np.r_[m.rule(rng),m.rule(rng)]
    a,x,y,z=np.indices((2,4,4,4)).reshape(4,-1)
    keys=[a]+[a*8+4*p[x]+2*p[y]+p[z] for p in P[:3]]+[np.arange(128)]
    A=t[keys[g+1]];B=u[keys[h+1]]
    lookup=np.argsort(2*P[g]+P[h])
    flips=[keys[-1]+4*(lookup[(2*P[g,y]+P[h,y])^b]-y) for b in [2,1]]
    fa,fb=flips
    good=(A!=A[fa])&(B!=B[fb])
    assert good.any() and np.array_equal(A,A[fb]) and np.array_equal(B,B[fa])
    demo=np.flatnonzero(good)[:3]
    cases=np.stack([demo,fa[demo],fb[demo]],1).reshape(-1)
    ids=rng.integers(128,size=6144)
    Y=A[ids]^(rng.random(len(ids))<.125)
    Z=B[ids]^(rng.random(len(ids))<.125)
    C=rng.integers(2,size=len(ids))
    binary=lambda y:np.stack([1-y,y],1)
    pa,pb=[binary(.125+.75*w) for w in (A,B)]
    joint=(pa[:,:,None]*pb[:,None,:]).reshape(128,4)
    targets=[pa,pb,joint,np.full((128,2),.5)]
    out=dict(seed=seed,g=g,h=h,inputs=np.stack([a,x,y,z],1)[cases].tolist(),truth=[q[cases].tolist() for q in targets],budgets=[])
    for n in [256,4096]:
        questions=[]
        predictions=[]
        for Yq,truth in zip([Y,Z,2*Y+Z,C],targets):
            size=truth.shape[1]
            models=[]
            pred=[]
            for j,K in enumerate(keys):
                count=np.full((K.max()+1,size),.5)
                online=0.
                for b,v in zip(K[ids[:n]],Yq[:n]):
                    q=count[b]/count[b].sum()
                    online+=(q@q+1-2*q[v])/2
                    count[b,v]+=1
                q=count[K]/count[K].sum(1,keepdims=True)
                val=q[ids[4096:]]
                loss=((val-np.eye(size)[Yq[4096:]])**2).sum(1).mean()/2
                models.append(dict(loss=loss,online=online/n,excess=((q-truth)**2).sum(1).mean()/2,example=q[cases].tolist()))
                pred.append(q.argmax(1))
            questions.append(models)
            predictions.append(pred)
        L=np.array([[v['loss'] for v in ms] for ms in questions])
        bits=np.array([0,1,1,1,2])
        def pick(ref):
            return [min(np.flatnonzero(l<=z+.02),key=lambda j:(bits[j],l[j])) for l,z in zip(L,ref)]
        shared=int(L[:2,1:4].mean(0).argmin()+1)
        methods={}
        for name,sel in [('direct',L.argmin(1)),('small',pick(L.min(1))),('relative',pick(L[:,4])),('shared',[shared]*4),('full',[4]*4)]:
            ok=good.copy()
            metrics=[]
            for j,(base,change,other) in enumerate([(A,fa,fb),(B,fb,fa)]):
                p=predictions[j][sel[j]]
                same=p==p[other]
                changed=p!=p[change]
                ok &= same&changed
                metrics.append([same.mean(),changed[base!=base[change]].mean()])
            methods[name]=dict(choice=list(map(int,sel)),bits=bits[sel].mean(),excess=[questions[j][v]['excess'] for j,v in enumerate(sel)],reversal=ok.sum()/good.sum(),metrics=metrics)
        out['budgets'].append(dict(models=questions,methods=methods))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(880,900)]))
