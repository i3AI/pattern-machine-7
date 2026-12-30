import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.633.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-8)
def check(r):
    k=r['k'];stream=m.source(k);A,order=next(stream);eq(order,r['order'])
    samples={v['t']:v for v in r['samples']}
    losses=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    C=np.zeros((6,12,12));D=np.zeros((12,12,12))
    G=[];R=[];W=[]
    hi=lo=prev=-1;n=0;lag=None
    pos=0
    for t,(j,a,y,d,sign,flip,idx) in enumerate(stream):
        pos=(pos+sign)%8;assert d==order[pos] and sorted(idx)==list(range(196))
        assert j in (range(48) if t<1024 else range(48,88) if t<1536 else range(88,112))
        if t:assert flip==int(sign!=r['trace'][t-1][1])
        X=m.old.patch(a)@A;I,H=idx[:2],idx[2:];T=y.ravel()
        F=np.array([X@w for w in W]).reshape(-1,196)
        if t:
            b=np.ones(len(W))/len(W)
            def norm(v):
                w=v[:len(W)]
                return .15*b+.85*w/w.sum() if w.sum() else b
            live=norm(C[hi,lo])
            P=np.stack([live,b,norm(C[:,lo].sum(0)),np.pad(lag,(0,len(W)-len(lag))) if lag is not None else b,norm(D[prev,lo])]);lag=live
            z=P*np.exp(-((F[:,I]-T[I])**2).sum(1)/.08);z/=z.sum(1,keepdims=True)
            local=X@np.linalg.lstsq(np.vstack((X[I],np.sqrt(.004)*np.eye(9))),np.r_[T[I],np.zeros(9)],rcond=None)[0]
            pred=np.stack([np.vstack([P@F,np.zeros(196),T]),np.vstack([z@F,local,T])])
            eq(losses[t],np.square(pred[:,:,H]-T[H]).mean(2))
            if t in samples:
                v=samples[t]
                for key,value in dict(a=a,y=y,I=I,pred=pred.reshape(2,7,14,14)).items():eq(v[key],value)
                eq(np.array(v['p'])[:,:len(b)],P);eq(np.array(v['q'])[:,:len(b)],z)
        def select(e,last,cap):
            if len(e)<cap and (not len(e) or min(e)>.35):return len(e)
            return int(np.argmin(e-.15*(np.arange(len(e))==last)))
        i=select(((F-T)**2).sum(1)/max(T@T,1e-9),lo,12)
        if i==len(W):G.append(.001*np.eye(9));R.append(np.zeros(9));W.append(None)
        G[i]+=X.T@X;R[i]+=X.T@T;W[i]=np.linalg.solve(G[i],R[i])
        old=hi
        if t:
            c=C[:n,lo]
            hi=select(np.square(c/(c.sum(1,keepdims=True)+.001)-np.eye(12)[i]).sum(1),hi,6)
            n=max(n,hi+1);C[hi,lo,i]+=1
            if prev>=0:D[prev,lo,i]+=1
        prev,lo=lo,i
        assert r['trace'][t]==[d,sign,flip,i,hi,int(hi!=old)],(k,t)
    trace=np.array(r['trace'])
    for i,ix in enumerate(m.groups(trace)):
        for h in range(2):eq(np.mean(losses[ix,h],0),r['cost'][5*h+i])
        if i<4:assert r['samples'][2*i+1]['t']==ix[np.argmax(losses[ix,1,0]-losses[ix,1,1])]
    v=trace[768:]
    return k,round(v[v[:,2]==0,5].mean(),3),np.unique(v[:,3]).size
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([633,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

