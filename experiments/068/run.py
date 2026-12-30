from pathlib import Path
import json,importlib.util,itertools
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'067/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def simulate(seed):
    rng=np.random.default_rng(seed)
    f=np.roll(np.arange(3),rng.choice([-1,1]))
    g=np.arange(3);i,j=rng.permutation(3)[:2];g[i]=j
    cycle=int(rng.integers(2))
    law=np.stack([f,g])[[cycle,1-cycle]]
    P=.075+.775*m.eye[law]
    x=rng.integers(3,size=96);acts=rng.integers(2,size=96)
    u=rng.random(96)
    starts=rng.integers(3,size=96)
    lengths=rng.integers(2,4,size=96)
    episodes=rng.integers(2,size=(96,3))
    coins=rng.random(96)
    seqs=[np.array(list(itertools.product([0,1],repeat=h))) for h in [1,2,3,8]]+[rng.integers(2,size=(256,64))]
    endpoints=[m.apply(m.allrules,s) for s in seqs]
    def alternatives(p):
        w=p[np.arange(2)[None,:,None],np.arange(3),m.allrules].prod((1,2))
        assert np.isclose(w.sum(),1)
        out=[]
        for seq,z in zip(seqs,endpoints):
            avg=np.stack([w@(z==i).reshape(len(w),-1) for i in range(3)],1).reshape(len(seq),3,3)
            out.append(np.stack([m.product(m.eye[p.argmax(2)],seq),m.product(p,seq),avg]))
        assert np.allclose(out[0][1:],p)
        return out
    def condition(det,kind):
        true=m.eye[law] if det else P
        obs=(u[:,None]>true[acts,x].cumsum(1)).sum(1)
        counts=np.zeros_like(P);np.add.at(counts,(acts,x,obs),1)
        totals=counts.sum(2,keepdims=True)
        fit=np.where(totals,counts/np.maximum(totals,1),1/3)
        ideal=alternatives(true);models=alternatives(fit)
        def batch(pred):
            return np.stack([pred[h-1][:,int(''.join(map(str,a[:h])),2),b] for h,a,b in zip(lengths,episodes,starts)])
        target=batch(ideal)[:,kind]
        actual=(coins[:,None]>target.cumsum(1)).sum(1)
        def combine(pred):
            p=batch(pred)
            loss=(((p-m.eye[actual][:,None])**2).sum(2)/2).cumsum(0)
            w=np.exp(-4*np.vstack([np.zeros(3),loss]));w/=w.sum(1,keepdims=True)
            return w,int(loss[-1].argmin()),(w[:-1,:,None]*p).sum(1)
        w,k,before=combine(models)
        ow,_,_=combine(ideal)
        tests=[]
        for h in [3,4]:
            goal=ideal[h][kind];pred=models[h]
            def score(v):
                assert np.allclose(v.sum(2),1)
                err=((v-goal)**2).sum(2)/2
                return dict(error=err.mean(),cycle=err[255*cycle].mean() if h==3 else None,
                    examples=v[[0,1,127,255]].round(6).tolist())
            stats={name:score(v) for name,v in zip(['top','step','fixed'],pred)}
            stats.update(select=score(pred[k]),mix=score(np.einsum('i,ijkl->jkl',w[-1],pred)),
                         informed=score(np.einsum('i,ijkl->jkl',ow[-1],ideal[h])))
            tests.append(dict(models=stats,truth=goal[[0,1,127,255]].round(6).tolist()))
        return dict(fit=fit.tolist(),weights=w.round(6).tolist(),selected=k,tests=tests,actual=actual.tolist(),
                    prior=before.round(6).tolist())
    out=dict(seed=seed,cycle=cycle,law=law.tolist(),scripts=[s[[0,1,127,255]].tolist() for s in seqs[-2:]],
        deterministic=condition(True,0),step=condition(False,1),fixed=condition(False,2))
    assert out['fixed']['fit']==out['step']['fit']
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([simulate(i) for i in range(1320,1340)]))
