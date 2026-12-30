import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.642.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def check(r):
    k=r['k'];Z=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    groups,refs,R,X,Y,I=m.source(k)
    from pm7.integrated.r639.anchors import Ties
    allz=[]
    for j in range(2):
        ties=Ties(256,refs[j]);zs=[]
        for t in range(1536):
            mask,_,_=ties.routing();v=m.sufficient(X[j,t],Y[j,t])
            zs.append(m.solve(mask.astype(float)@v));ties.update(X[j,t],Y[j,t])
        allz.append(np.stack(zs))
    age=(191/192)**np.arange(1535,-1,-1)
    b=np.sqrt(age/age.sum())[:,None]
    for d in range(2):
        A=allz[1-d].reshape(1536,-1)*b;B=allz[d].reshape(1536,-1)*b
        dense=np.linalg.solve(A.T@A+.002*np.eye(128),A.T@B)
        costs=[];fits=[]
        for i in range(32):
            a=A[:,4*i:4*i+4]
            w=np.linalg.solve(a.T@a+.002*np.eye(4),a.T@B)
            costs.append((np.square(a@w-B).sum(0)+.002*np.square(w).sum(0)).reshape(32,4).sum(1))
            fits.append(w)
        ids=np.argmin(costs,axis=0)
        eq(np.mean(groups[d,refs[d]]==groups[1-d,refs[1-d,ids]]),r['quality'][d])
        for s in r['samples'][2*d:2*d+2]:
            eq(ids,s['ids'])
            now=np.array(s['now']);P=np.array(s['pred']);index=s['index']
            T=np.stack([now[l]@fits[l][:,j*4:j*4+4] for j,l in enumerate(ids)])
            eq(T,s['translated']);eq(P[0,0],(T[index]*X[d,s['t']]).sum(1))
            eq(P[0,5],((now.ravel()@dense).reshape(32,4)[index]*X[d,s['t']]).sum(1))
    for j,s in enumerate(r['samples']):
        t=s['t'];d=j//2 if j<4 else j%2;a=1-d if j<4 else d
        eq(s['I'],I[a,t]);eq(s['x'],X[a,t,I[a,t]]);eq(s['y'],Y[a,t,I[a,t]])
        eq(s['q'],X[d,[t,t+1,t+8]]);eq(s['target'],Y[d,[t,t+1,t+8]])
        errors=np.square(np.array(s['pred'])-np.array(s['target'])[:,None])
        v=errors.mean(2)
        if j>=4:v[0]=np.delete(errors[0],I[d,t],axis=1).mean(1)
        eq(v,Z[t,d,:,:v.shape[1]])
    for i,(t,j) in enumerate([(1536,0),(2048,1),(1024,0),(1024,1),(2560,0),(2560,1)]):
        eq(Z[t:t+512,j].mean(0),r['cost'][3*i:3*i+3])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([642,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

