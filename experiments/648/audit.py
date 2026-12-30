import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.648.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def check(r):
    k=r['k'];Z=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    g,refs,R,X,Y,I,law,ph,M=m.source(k);eq(law,r['law']);eq(law[48:,1],law[:-48,0])
    live=np.random.default_rng([648,k,1]).integers(2,size=5632);live[1536:]=k%2
    rng=np.random.default_rng([648,k,2]);u=m.Recognize(refs);h=m.Higher(k)
    samples={s['t']:s for s in r['samples']};full=k<2;end=max(samples)
    records={};labels=np.zeros(32,int)
    for t,a in enumerate(live):
        d=1-a;J=I[a,t]
        if t>=1536 and t%4==0:
            x,y,q,target=m.probe(rng,t,a,g,R,law,M)
            if t in samples:
                v=samples[t]
                for name,val in dict(x=x,y=y,q=q,target=target).items():eq(v[name],val)
                loss=np.square(np.array(v['pred'])-target)
                for j in range(4):eq(loss[:,g[d]==j].mean(1),Z[(t-1536)//4,j])
        if not full or t>end:continue
        if t>1 and live[t-2]==live[t-1]==a:
            F=u.mem[a].predictors(u.F[a],labels)[0,0]
            if a==k%2:
                records[t]=h.encode(F,*[v.reshape(32,4) for _,v in u.hist[-2:]])
            if t in samples:
                s=samples[t];eq(s['rules'][1],F)
                ix=[i for i in records if i+32<t and i+32 in records and np.all(live[i:i+33]==a)]
                A=np.stack([records[i][1][0] for i in ix]);B=np.stack([records[i+32][0].ravel() for i in ix])
                W=np.linalg.solve(A.T@A+np.eye(33),A.T@B)
                eq((records[t][1][0]@W).reshape(32,4,4),s['rules'][0])
                eq((records[t-96][1][0]@W).reshape(32,4,4),s['rules'][5])
                L=u.ties[a].routing()[0]
                est=np.stack([np.linalg.solve(x[l].T@x[l]+.002*l.sum()*np.eye(4),x[l].T@y[l]) for l in L])
                eq(est,s['s'])
                _,idx,ok=u.ties[d].routing()
                for j,b in enumerate(s['rules']):
                    msg=np.einsum('bi,bij->bj',est,b).ravel()@u.translate[d][0].W
                    eq((q*msg.reshape(32,4)[idx]).sum(1)*ok,s['pred'][j])
        u.update(a,X[a,t],Y[a,t],labels)
    A,n=m.groups(Z,law);eq(A,r['cost']);assert n==r['count']
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([648,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

