import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.657.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
from pm7.integrated.r656.link import tags
def encode(y,i):
    return np.stack([np.outer(np.r_[1,tags[i]],np.r_[1,v]).ravel() for v in y])
def check(r):
    k=r['k'];x=m.stream(k);H=np.load(m.here/'scores.npy')[k]
    G=np.zeros((3,3,25,50));A=np.zeros((4,2,2,3));bad=x.copy()
    def w(a,b,n=25):
        s=G[a,b];v=np.linalg.solve(np.eye(n)+s[:n,:n],s[:n,25:])
        v[:,0]=0;v[0,0]=1
        return v
    totals=np.zeros((3,4));count=np.zeros(3);hist=[]
    for j in range(4):
        for n in range(304):
            t=j*3072+4+n*10;test=224<=n<288
            s,*slots=r['trace'][j*304+n];d=2-s
            assert s==2*((k+j//2)%2 if test else n//16%2)
            ids=[s] if test else [s,1]
            good=[a for a in ids if not n or a in hist[-1]]
            M={a:encode(x[t:t+8,a],slots[a]) for a in ids}
            bad[t:t+10,d]=3
            if test:
                bad[t:t+10,1]=5
                v=M[s];z=v@w(s,1)
                sep=np.stack([np.outer(b[::5],b[:5]).ravel() for b in z])
                recent=np.zeros_like(v);recent[:,0]=1;recent=hist[-8].get(s,recent)
                ctx=encode(np.tile(totals[s]/count[s],(8,1)),slots[s])
                b=w(1,d)[:,1:5]
                a=np.stack([z@b,sep@b,v[:,:5]@w(s,1,5)[:,:5]@w(1,d,5)[:,1:5],recent@w(s,1)@b,ctx@w(s,1)@b,np.tile(totals[d]/count[d],(8,1)),v@w(s,d)[:,1:5]])
                eq(((a-x[t:t+8,d])**2).mean((1,2)),H[j,n-224,[0,1,2,3,4,5,7]])
                for u in r['samples']:
                    if t==u['t']:
                        eq(u['m'],v[0]);eq(u['z'],z[0]);eq(u['target'],x[t,d])
                        eq(np.array(u['pred'])[[0,1,2,3,4,5,7]],a[:,0]);eq(u['pred'][6],u['b']@b)
                        eq(u['b'][1:5],x[t,1])
            else:
                for h,(l,o) in enumerate([(s,1),(1,s),(s,d)]):
                    if h<2 and n>=104 and len(good)==2:
                        y=x[t:t+8,o]
                        A[j,int(n>=288),h]+=np.r_[np.square(M[l]@w(l,o)[:,1:5]-y).mean(),np.square(totals[o]/count[o]-y).mean(),1]
                    y=M[o] if h<2 else encode(x[t:t+8,o],0)
                    G[l,o]+=M[l].T@np.c_[M[l],y]
            for a in good:totals[a]+=x[t:t+8,a].sum(0);count[a]+=8
            hist.append(M)
    eq(A,r['edges'])
    for i in range(6):
        eq(H[[j for j in range(4) if (k+j)%2==i%2 and (i<2 or j//2==i//2-1)]].reshape(-1,8).mean(0),r['cost'][i])
    original=m.transfer;out=[]
    def capture(*args):
        p,z=original(*args);out.append(p[:6]);return p,z
    m.transfer=capture
    alt,_=m.simulate(k,bad);eq(alt['trace'],r['trace'])
    z=np.stack(out);out.clear()
    a,h=m.simulate(k,x);eq(h,H);eq(z,np.stack(out));m.transfer=original
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([657,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

