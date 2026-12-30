import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.643.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def check(r):
    k=r['k'];Z=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    g,refs,R,X,Y,I=m.source(k);live=np.array(r['live']);assert np.all(live[1536:2048]==1) and np.all(live[2048:2560]==0)
    from pm7.integrated.r641.correct import Ties,posterior
    links=[Ties(256,v) for v in refs]
    F=np.zeros((2,32,4,4));H=np.zeros((2,32,4,8));mass=np.zeros(2)
    P=np.zeros((2,32,4));pairs=[[],[]];prev=None
    samples={s['t']:s for s in r['samples']};growth=[]
    for t,a in enumerate(live):
        d=1-a;L,i,ok=links[a].routing();x=X[a,t];y=Y[a,t];idx=I[a,t]
        if t in [1536,2048]:assert len(pairs[d])==r['counts'][d]
        S=L[:,idx].astype(float)@m.sufficient(x[idx],y[idx])
        z=.9*posterior(S,P[a],.0025)[0]+.1*posterior(S,np.zeros_like(P[a]),.25)[0]
        pred=(z[i]*x).sum(1)*ok
        eq(np.mean(np.delete((pred-y)**2,idx)),Z[t,0,7])
        if t in samples:
            item=samples[t]
            for key,val in dict(I=idx,x=x[idx],y=y[idx]).items():eq(item[key],val)
            off=1536<=t<2560;receiver=d if off else a
            target=Y[receiver,[t,t+1,t+8]]
            eq(target,item['target']);eq(X[receiver,[t,t+1,t+8]],item['q'])
            e=(np.array(item['pred'])-target[:,None])**2
            cost=e.mean(2)
            if off:
                A,B,C=[np.stack(s).reshape(len(s),128) for s in zip(*pairs[d])]
                w=(191/192)**np.arange(len(A)-1,-1,-1);Q=np.sqrt(w/w.sum())[:,None]
                D=links[d].routing()
                for j,v in [(0,A),(1,B)]:
                    b=np.linalg.solve((v*Q).T@(v*Q)+.002*np.eye(128),(v*Q).T@(C*Q))
                    vec=(z.ravel()@b).reshape(32,4)
                    eq((vec[D[1]]*X[d,t]).sum(1)*D[2],item['pred'][0][j])
                eq(cost,Z[t,:,:7])
            else:
                cost[0]=np.delete(e[0],idx,axis=1).mean(1);eq(cost,Z[t,:,7:])
        complete=m.solve(L.astype(float)@m.sufficient(x,y))
        if t and a==live[t-1]:
            H[a]*=191/192;mass[a]=mass[a]*191/192+1
            H[a]+=prev[:,:,None]*np.column_stack([prev,complete])[:,None,:]
            F[a]=np.linalg.solve(H[a,:,:,:4]+.002*mass[a]*np.eye(4),H[a,:,:,4:])
        elif t:pairs[a].append((projected,prev,complete))
        links[a].update(x,y)
        P[a]=(z[:,None]@F[a])[:,0];P[d]=(P[d,:,None]@F[d])[:,0]
        projected=(complete[:,None]@F[a])[:,0];prev=complete
        if t<160:growth.append(np.linalg.norm(F.reshape(-1,4,4),axis=(1,2)).max())
    for i,t in enumerate([1536,2048,1024,2560]):
        columns=slice(7) if i<2 else slice(7,10)
        eq(Z[t:t+512,:,columns].mean(0),np.array(r['cost'])[i*3:i*3+3,:7 if i<2 else 3])
    return k,round(float(max(growth)),2)
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([643,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

