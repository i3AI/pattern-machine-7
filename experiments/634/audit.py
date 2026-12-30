import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.634.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-8)
def check(r):
    k=r['k'];stream=m.source(k);A,order=next(stream);eq(order,r['order'])
    samples={v['t']:v for v in r['samples']}
    losses=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    trace=np.array(r['trace']);U=m.Context();hist=np.zeros((6,8,12))
    eye=np.eye(12);cmd=np.eye(8);prev=-1
    for t,(j,a,y,d,rule,flip,idx,c) in enumerate(stream):
        assert d==order[rule,c] and sorted(idx)==list(range(196))
        assert j in (range(48) if t<2048 else range(48,88) if t<3072 else range(88,112))
        if t:assert flip==int(rule!=trace[t-1,1])
        X=m.old.patch(a)@A;I,H=idx[:2],idx[2:];T=y.ravel()
        assert prev==U.high.last
        if t in samples or t%101==0:
            pred,p,q=U.issue(X,c,I,T[I],rule)
            pred=np.concatenate([pred,np.tile(T,(2,1,1))],1)
            if t in samples:
                v=samples[t]
                for key,value in dict(a=a,y=y,I=I,pred=pred.reshape(2,8,14,14),p=p,q=q).items():eq(v[key],value)
            eq(losses[t],np.square(pred[:,:,H]-T[H]).mean(2))
            base=(np.arange(12)<U.low.size)/max(1,U.low.size)
            def norm(w):return .15*base+.85*w/w.sum() if w.sum() else base
            def counts(ar):return cmd[ar[:,5]].T@eye[ar[:,3]]
            a0=trace[:t];recent=a0[-8:];arc=np.zeros(12)
            for end in list(range(8,t-7,4))[-64:]:
                M=counts(a0[end-8:end])
                if M[c].sum():
                    errors=sum(1 for v in recent if M[v[5]].sum() and M[v[5]].argmax()!=v[3])
                    arc+=np.exp(-errors)*M[c]/M[c].sum()
            for jj,w in zip([0,1,2,4,5,6],[hist[prev,c],base,counts(a0)[c],counts(recent)[c],arc,counts(a0[a0[:,1]==rule])[c]]):eq(norm(w),p[jj])
            if t>=2:
                # Lag is the previous prior even if a new map was just selected.
                eq(p[3],last_prior)
            last_prior=p[0]
        else:
            base=(np.arange(12)<U.low.size)/U.low.size
            last_prior=norm(hist[prev,c]);U.lag=last_prior
        lo,hi=U.update(X,T,c,rule)
        assert trace[t,:6].tolist()==[d,rule,flip,lo,prev,c]
        if t>=7 and t%4==3:
            w=trace[t-7:t+1]
            M=hist/(hist.sum(2,keepdims=True)+.001)
            errs=((M[:,w[:,5]]-eye[w[:,3]])**2).sum((1,2))/8
            n=np.sum(hist.sum((1,2))>0)
            prev=n if n<6 and (n==0 or errs[:n].min()>.35) else int(np.argmin(errs[:n]-.15*(np.arange(n)==prev)))
            hist[prev]+=cmd[w[:,5]].T@eye[w[:,3]]
            assert hi==prev
    for i,ix in enumerate(m.groups(trace)):
        for h in range(2):eq(np.mean(losses[ix,h],0),r['cost'][6*h+i])
        if i<4:
            assert all(len(set(trace[t-8:t+1,1]))==1 and trace[t,5] not in trace[t-8:t,5] for t in ix)
            assert r['samples'][2*i+1]['t']==ix[np.argmax(losses[ix,0,0]-losses[ix,0,5])]
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([634,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

