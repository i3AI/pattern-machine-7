from pathlib import Path
import json,itertools
import numpy as np
eye=np.eye(3)
allrules=np.array(list(itertools.product(range(3),repeat=6))).reshape(-1,2,3)
def soft(w):
    e=np.exp(w-w.max(-1,keepdims=True))
    return e/e.sum(-1,keepdims=True)
def apply(rules,seq):
    states=np.broadcast_to(np.arange(3),(len(rules),len(seq),3)).copy()
    for a in seq.T:
        states=rules[np.arange(len(rules))[:,None,None],a[None,:,None],states]
    return states
def product(P,seq):
    z=np.broadcast_to(eye,(len(seq),3,3))
    for a in seq.T:z=z@P[a]
    return z
def update(w,p,start,seq,y):
    states=[eye[start]]
    for a in seq:states.append(states[-1]@p[a])
    delta=-eye[y]/max(states[-1][y],1e-15)
    g=np.zeros_like(w)
    for a,h in reversed(list(zip(seq,states))):
        g[a]+=np.outer(h,delta)
        delta=p[a]@delta
    return p*(g-(p*g).sum(-1,keepdims=True))
def world(seed,mixed):
    rng=np.random.default_rng(seed)
    f=np.roll(np.arange(3),rng.choice([-1,1]))
    g=np.arange(3);i,j=rng.permutation(3)[:2];g[i]=j
    cycle=int(rng.integers(2))
    law=np.stack([f,g])[[cycle,1-cycle]]
    scripts=[np.array(list(itertools.product([0,1],repeat=8))),rng.integers(2,size=(256,64))]
    start=int(rng.integers(3))
    w=rng.normal(0,.05,(2,3,3));M=np.zeros_like(w);V=M.copy()
    count=np.ones_like(w)
    table={};rules=allrules
    out=[];stream=[]
    for t in range(1,97):
        n=1 if mixed and t%2==1 else int(rng.integers(2,4))
        a=rng.integers(2,size=n)
        values=apply(rules,a[None,:])[:,0,start]
        y=int(apply(law[None],a[None,:])[0,0,start])
        P=soft(w);mean=eye[rules].mean(0);single=count/count.sum(-1,keepdims=True)
        key=(start,tuple(a))
        predictions=dict(posterior=eye[values].mean(0),first=eye[values[0]],average=product(mean,a[None])[0,start],
                         neural=product(P,a[None])[0,start],isolated=product(single,a[None])[0,start],
                         lookup=table.get(key,np.ones(3)/3))
        stream.append(dict(start=start,actions=a.tolist(),actual=y,before={k:v.round(6).tolist() for k,v in predictions.items()},survivors=len(rules)))
        table[key]=eye[y]
        if n==1:count[a[0],start,y]+=1
        rules=rules[values==y]
        assert np.any(np.all(rules==law,axis=(1,2)))
        grad=update(w,P,start,a,y)
        M=.9*M+.1*grad;V=.999*V+.001*grad**2
        w-=.1*(M/(1-.9**t))/(np.sqrt(V/(1-.999**t))+1e-8)
        start=y
        if t not in [4,16,96]:continue
        entry=dict(t=t,left=len(rules),tables=len(table),tests=[],learned=soft(w).round(6).tolist())
        for seq in scripts:
            truth=apply(law[None],seq)[0]
            z=apply(rules,seq)
            preds=dict(posterior=eye[z].mean(0),first=eye[z[0]],average=product(eye[rules].mean(0),seq),neural=product(soft(w),seq),
                    isolated=product(count/count.sum(-1,keepdims=True),seq),lookup=np.full(truth.shape+(3,),1/3))
            def score(p):
                assert np.allclose(p.sum(2),1)
                return dict(error=float(((p-eye[truth])**2).sum(2).mean()/2),mass=float((p*eye[truth]).sum(2).mean()),
                    spread=float(max(np.ptp(p[truth==u],axis=0).max() for u in range(3) if np.any(truth==u))),
                    distinct=len(np.unique(p.reshape(-1,3).round(6),axis=0)),examples=p[[0,1,127,255]].round(6).tolist())
            entry['tests'].append(dict(models={k:score(p) for k,p in preds.items()},scripts=seq[[0,1,127,255]].tolist(),actual=truth[[0,1,127,255]].tolist()))
            if seq.shape[1]==8:
                for k,p in preds.items():entry['tests'][0]['models'][k]['rare']=float((p[255*cycle]*eye[truth[255*cycle]]).sum()/3)
        out.append(entry)
    return dict(cycle=cycle,law=law.tolist(),stream=stream,checkpoints=out)
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([dict(seed=i,hidden=world(i,False),mixed=world(i,True)) for i in range(1300,1320)]))
