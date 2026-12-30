import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.636.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def check(r):
    k=r['k'];stream=m.source(k);A,F,order,holes=next(stream);u=m.Link()
    eq(holes,r['holes']);eq(order,r['order']);eq(sorted(holes.flatten()),range(8))
    samples={v['t']:v for v in r['samples']}
    scores=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    trace=np.array(r['trace']);goals=np.random.default_rng([636,1,k])
    M=np.zeros((12,12));D=M.copy();last=-1;match=[]
    for t,(rule,age,c,d,a,b) in enumerate(stream):
        assert d==order[rule,c]
        if t:assert age==(trace[t-1,1]+1 if rule==trace[t-1,0] else 0)
        if b is not None:assert c not in holes[rule]
        if 2816<=t<3840:
            assert a is None
            h=holes[rule];z=b[0];g=int(goals.integers(2))
            pred=u.signal()[:,h];y=np.stack([z@F[order[rule,i]] for i in h])
            out=np.einsum('mhi,rj,ijk->mhrk',pred,z,u.b.W,optimize=True)
            choice=np.sum((out-y[g])**2,(2,3)).argmin(1)
            eq(scores[t-2816,:7],np.mean((out-y)**2,(1,2,3)))
            eq(scores[t-2816,7:14],choice!=g)
            if t in samples or t%100==0:
                eq(u.pairs,M);eq(u.delay,D);eq(u.matched,match)
                def trans(x,n):
                    if x.sum():return x/x.sum()
                    return (np.arange(12)<n)/n
                for l in range(2):
                    for idx,v in [(0,u.branches[0].bank),(1,u.B.bank),(2,u.branches[1].bank),(3,u.branches[2].bank),(5,u.A.bank),(6,u.branches[3].bank)]:
                        j=v.last
                        if idx==5:j=min(range(v.size),key=lambda i:sum(np.sum((v.W[i,x]-np.eye(12)[w])**2) for x,w in match))
                        n=u.b.size if idx==1 else u.a.size
                        p=.85*trans(v.W[j,h[l]],n)+.15*trans(np.zeros(12),n)
                        bridge={0:M,2:np.eye(12),3:D,5:M,6:u.freq[0]@u.freq[1].T}.get(idx)
                        if bridge is not None:p=sum(q*trans(row*(np.arange(12)<u.b.size),u.b.size) for q,row in zip(p,bridge))
                        eq(pred[idx,l],p)
            if t in samples:
                for key,val in dict(p=pred,y=y,pred=out,z=z,choice=choice,h=h,goal=g).items():eq(samples[t][key],val)
        if 1536<=t<2048 or t>=3840:
            o=u.picture()[:,c]@u.a.W[:,:,0]@a[0].T
            eq(scores[t-1536 if t<2048 else t-3328,14:],np.mean((o-a[1].T)**2,1))
            if t in samples:eq(samples[t]['pred'],o.reshape(4,14,14))
        i,j=u.update(c,d,a,b)
        eq(trace[t],[rule,age,c,d,i,j])
        if a is not None and b is not None:
            M[i,j]+=1
            if last>=0:D[last,j]+=1
            last=i
        if 2816<=t<3840 and M[:,j].sum():match=(match+[(c,M[:,j].argmax())])[-8:]
    eq(M,r['pairs']);assert M.sum()==256
    for i,ix in enumerate(m.groups(trace)):
        for l in range(2):eq(scores[ix,l*7:l*7+7].mean(0),r['cost'][i+4*l])
    for i,ix in enumerate([slice(512),slice(512,None),slice(512,576)]):eq(scores[ix,14:].mean(0),r['cost'][i+8][:4])
    return k,int((M.sum(0)>0).sum())
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([636,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

