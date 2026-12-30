import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.651.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
def check(rows):
    X=m.source();N=6144;u=m.Loop()
    H=np.load(m.here/'scores.npy');S=np.load(m.here/'slots.npy')
    assert np.isfinite(H).all()
    y=np.arange(2,4*N,3)
    for k,r in enumerate(rows):
        eq(X[:N,k],X[:N,k+12]);eq(X[2*N:3*N,k],X[N:2*N,k+12])
        v=np.stack([H[(y//N==j)&(y%N>=768)&(y%N<=N-9),:,:, :].mean(0) for j in range(4)])
        a,b,c,d=v[[k%2,1-k%2,k%2+2,3-k%2],:,k]
        eq(r['cost'],np.vstack([(a+c)/2,(b+d)/2,c,d,v[2,:,k],v[1,:,k+12],a,b]))
        eq(r['win'],np.array(r['cost'])[:,0]<np.array(r['cost'])[:,5])
        for s in r['samples']:
            t=s['t'];U=np.array(s['inputs']);p=np.array(s['pred'])
            eq(U[:,7,1:],np.tile(X[t-3:t+1,k].flatten(),(2,1)))
            eq(U[0,0,5:9],X[t,k]@s['matrix'])
            eq(s['target'],X[[t+1,t+8],k]);eq(s['slot'],S[t//3,k])
            eq(((p-np.array(s['target'])[:,None])**2).mean(2),H[t//3,:,k])
    # Independent batch solutions for one stream per starting order, all readouts.
    examples=[];hist=[];P=np.random.default_rng([651,99]).normal(0,.25,(16,4))
    for t,x in enumerate(X):
        out=u.observe(t,x)
        if out is None:continue
        U,p,A,idx=out
        eq(U[0,:,3,9:13],np.tanh(A.reshape(24,16)@P))
        if len(hist)>=32:eq(U[0,:2,2,9:13],hist[-32][0,:,0,9:13])
        if t in (770,6143,12287,18431,24569):
            for j,h in enumerate([1,8]):
                valid=y[y+h<=t]
                a=np.array(hist)[:len(valid),j].transpose(1,2,0,3)
                b=X[valid+h,:2].transpose(1,0,2)[:,None]
                at=a.swapaxes(2,3)
                W=np.linalg.solve(at@a+np.eye(17),at@b)
                eq((U[j,:2,:,None]@W)[:,:,0],p[j,:2])
        if t==N+770:
            for k in range(12,24):
                target=X[[t+1,t+8],k]
                eq(((p[:,k]-target[:,None])**2).mean(-1),H[t//3,:,k])
                examples.append(dict(t=t,inputs=U[:,k],matrix=A[k],target=target,pred=p[:,k],slot=int(idx[k])))
        hist.append(U[:,:2].copy())
    (m.here/'isolated.json').write_text(json.dumps(examples,default=lambda a:a.tolist()))
    print('scores, examples, causal features, batch fits verified')
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    check(rows)
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([651,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

