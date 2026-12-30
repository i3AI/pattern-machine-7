import sys,importlib,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.645.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def check(r):
    k=r['k'];Z=np.load(m.here/'scores.npy',mmap_mode='r')[k]
    g,refs,R,X,Y,I=m.source(k)
    live=np.random.default_rng([645,k,1]).integers(2,size=3072);live[1536:2304]=k%2
    from pm7.integrated.r644.ground import Machine,posterior,sufficient
    u=Machine(refs);pairs=[];zs=[];samples={v['t']:v for v in r['samples']}
    for t,a in enumerate(live[:2304]):
        x=X[a,t];y=Y[a,t];J=I[a,t];d=1-a
        if t==1536:
            A,B,C=map(np.stack,zip(*pairs))
            T,L=[np.linalg.solve(Q.T@Q+np.eye(128),Q.T@C) for Q in (A,B)]
        if t in samples:
            s=samples[t]
            if t>=1536:
                v=u.correct(a,x,J,y[J]);eq(v,s['v'])
                q=X[d,[t,t+1,t+8]]
                direct=u.forecast(a,d,v,q)[0][:,0];eq(s['pred'][0][1],direct[0])
                def fit(h):
                    ix=np.arange(t-h);ix=ix[(live[ix]==a)&(live[ix+h]==a)]
                    S=np.array(zs).reshape(-1,32,4)
                    w=(63/64)**np.arange(len(ix)-1,-1,-1);w/=w.sum()
                    prev=S[ix].transpose(1,2,0)*w
                    return np.linalg.solve(prev@S[ix].transpose(1,0,2)+.002*np.eye(4),prev@S[ix+h].transpose(1,0,2))
                F=fit(1);H=fit(8)
                p=(zs[-1].reshape(32,1,4)@F)[:,0] if live[t-1]==a else v[1].reshape(32,4)
                mask=u.ties[a].routing()[0][:,J]
                now=.9*posterior(mask.astype(float)@sufficient(x[J],y[J]),p,.0025)[0]+.1*v[2].reshape(32,4)
                def seq(z):return np.stack([z,(z[:,None]@F)[:,0],(z[:,None]@H)[:,0]]).reshape(3,128)
                raw=seq(now);sent=raw@T;eq(sent,s['sent']);eq(raw,s['source'])
                _,idx,ok=u.ties[d].routing()
                old=np.stack([sent[0],sent[0]@u.maps[d,d,1].W,sent[0]@u.maps[d,d,8].W])
                for j,b in [(0,sent),(2,old),(3,raw@L),(5,seq(v[2].reshape(32,4))@T)]:
                    eq((b.reshape(3,32,4)[:,idx]*q).sum(2)*ok,np.array(s['pred'])[:,j])
                eq(np.array(s['pred'])[:,1],direct)
        z=u.learn(a,x,y)
        if t and live[t-1]!=a and a==1-k%2:pairs.append((forecast,zs[-1],z))
        forecast=z@u.maps[a,a,1].W;zs.append(z)
    for t,s in samples.items():
        a=live[t];off=1536<=t<2304;d=1-a if off else a
        eq(s['I'],I[a,t]);eq(s['x'],X[a,t,I[a,t]]);eq(s['y'],Y[a,t,I[a,t]])
        target=Y[d,[t,t+1,t+8]];eq(target,s['target']);eq(s['q'],X[d,[t,t+1,t+8]])
        e=(np.array(s['pred'])-target[:,None])**2;score=e.mean(2)
        if not off:score[0]=np.delete(e[0],I[a,t],axis=1).mean(1)
        eq(score,Z[t,:,:7] if off else Z[t,:,7:])
    for j,t in enumerate([1536,1792,1024,2560]):
        v=Z[t:t+(512 if j else 64)].mean(0)
        eq(v[:,:7] if j<2 else v[:,7:],np.array(r['cost'])[3*j:3*j+3,:7 if j<2 else 4])
    eq(r['peak'],Z[:,0,7].max())
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([645,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

