from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-7)
rows=json.loads((here/'results.json').read_text())
for k,row in enumerate(rows):
    x,z,r=world(k);y=answer(z,r)
    held=[];last=[]
    for s in x:
        times,v=receive(s);assert len(times)==1536
        j=np.maximum.accumulate(np.where(np.isin(np.arange(len(s)),times),np.arange(len(s)),-1))
        check(v,np.vstack([s,np.zeros(8)])[j]);last.append(j);held.append(v)
    for n,b in zip((2,8),row['blocks']):
        V=np.column_stack(held[:n]);X=V-V[:6144].mean(0)
        mu,P=bases(V[:6144],np.random.default_rng([509,k,1,n]))
        check(V-mu,X)
        K=X[4:6144].T@X[:6140]
        diag=np.zeros_like(K)
        for j in range(n):
            ix=slice(8*j,8*j+8);diag[ix,ix]=K[ix,ix]
        for p,A in zip(P,(K-diag,diag,X[:6144].T@X[:6144])):
            val,Q=np.linalg.eigh(A+A.T)
            check(p.T@p,np.eye(4));check(p@p.T,Q[:,-4:]@Q[:,-4:].T)
        check(P[4].T@X.T,X.reshape(len(X),n,8).mean(1)[:,:4].T)
        predictions=[]
        for p in P:
            design=np.column_stack([np.ones(len(X)),X@p]);m=design.shape[1]
            B=np.linalg.lstsq(np.vstack([design[6144:7168],np.eye(m)]),np.vstack([y[6144:7168],np.zeros((m,8))]),rcond=None)[0]
            predictions.append(design[7172:12284]@B)
        pred=np.array(predictions)
        err=((pred-y[7172:12284])**2).reshape(7,5112,2,4).mean(-1)
        check(err.mean(1),b['cost'])
        for e,t in zip(b['samples'],[7172,12283,7172+int((err[0,:,0]-err[1,:,0]).argmax())]):
            assert t==e['t'];check(y[t],e['target']);check(pred[:,t-7172],e['pred']);check(err[:,t-7172],e['err'])
            check(np.array(last)[:n,t],e['last']);check(V[t].reshape(n,8),e['x'])
            for p,m in zip(P,e['code']):check(X[t]@p,m)
    if k%6==5:print(k,flush=True)
idx=np.random.default_rng([509,2]).integers(0,24,(50000,24))
z=json.loads((here/'estimates.json').read_text())
c=np.array([[b['cost'] for b in r['blocks']] for r in rows])
check(c.mean(0),z['cost'])
for h in range(2):
    for j in range(7):
        for l in range(2):
            a=100*(c[:,:,j,l]-c[:,:,h,l])/c[:,:,j,l]
            for p,d in enumerate([a[:,0],a[:,1],a[:,1]-a[:,0]]):
                check([d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),(d>0).sum(),d.min(),d.argmin()],z['effects'][p][h][j][l])
print('checked held inputs, training-only subspaces, disjoint labels, all decoders, scores, examples and paired contrasts')
