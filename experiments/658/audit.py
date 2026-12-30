import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.658.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def rebuild(k):
    x=m.stream(k);M,Y=m.expose(x)
    for j in range(4):
        for n in range(304):
            t=j*3072+4+10*n;s=2*(j//2 if 224<=n<288 else n//16%2)
            x[t:t+10,2-s]=9
            if 224<=n<288:x[t:t+10,1]=8
    assert np.array_equal(m.expose(x)[0],M)
    return M,Y
def check(r,M,Y):
    k=r['k'];H=np.load(m.here/'scores.npy')[k];p,h,options=m.layout(k)
    eq(h,r['h']);assert p[h]==k and set(p)==set(range(12))
    stats=np.zeros((2,2,12,25,50));cost=np.ones((2,2,12,2));raw=[[],[]]
    def fit(a,d):
        b=stats[a,d];w=np.linalg.solve(b[:,:,:25]+np.eye(25),b[:,:,25:])
        w[:,:,0]=0;w[:,0,0]=1;return w
    for j in range(4):
        for n in range(19):
            if 14<=n<18:
                if n!=14:continue
                a=j//2
                x=M[k,j,14:18,2*a].reshape(-1,25)
                mid=x@fit(a,0);pred=mid@fit(1-a,1)[:,:,1:5]
                corr=np.zeros(12);gain=np.zeros(12)
                for l,d in ((a,0),(1-a,1)):
                    v=np.concatenate(raw[l],1)
                    corr+=np.array([(np.corrcoef(b.T)[:4,4:]**2).sum() for b in v])
                    gain+=1-cost[l,d,:,0]/cost[l,d,:,1]
                eq(gain,r['routes'][j]['gain']);eq(corr,r['routes'][j]['corr'])
                for b,subset in enumerate(options):
                    eq(subset,r['options'][b])
                    path=np.stack([pred[max(subset,key=lambda i:q[i])] for q in (gain,corr)]+[pred[subset].mean(0),pred[subset[0]],pred[h],np.tile(np.concatenate(raw[1-a],1)[0,:,:4].mean(0),(512,1))])
                    eq(((path-Y[k,j])**2).mean(-1),H[j,b])
                    for s in r['samples'][2*j:2*j+2]:
                        i=s['i'];eq(s['target'],Y[k,j,i]);eq(s['x'],x[i]);eq(s['mid'],mid[:,i]);eq(s['pred'][b],path[:,i]);eq(s['paths'],pred[:,i])
            else:
                a=n%2
                z=M[p,j,n,1];x=np.broadcast_to(M[k,j,n,2*a],z.shape)
                raw[a].append(np.concatenate([x[:,:,1:5],z[:,:,1:5]],2))
                for d,(v,y) in enumerate(((x,z),(z,x))):
                    G=stats[a,d];prior=G[:,0,26:30]/np.maximum(1,G[:,0,:1])
                    for i,guess in enumerate([v@fit(a,d)[:,:,1:5],prior[:,None]]):
                        cost[a,d,:,i]+=((guess-y[:,:,1:5])**2).sum((1,2))
                    G+=v.transpose(0,2,1)@np.concatenate([v,y],2)
    for i in range(12):
        visits=[[0,2],[1,3],[0],[1],[2],[3]][i//2]
        eq(H[visits,i%2].mean((0,2)),r['cost'][i])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:arr=list(pool.map(rebuild,range(12)))
    M,Y=map(np.stack,zip(*arr));print([check(r,M,Y) for r in rows])
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([658,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

