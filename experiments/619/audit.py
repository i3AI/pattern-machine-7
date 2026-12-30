from run import *
from pm7.integrated.r619.message import mappings
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
rows=json.loads((here/'results.json').read_text())
scores=np.load(here/'scores.npy')
offset=0
for k,row in enumerate(rows):
    z,perm,m,groups=data(k);eq(np.sort(m),np.tile(np.arange(8),(len(m),1)))
    base=np.stack([(b[:,:,None]*o).sum(1) for b,o in private(z,perm)])
    rng=np.random.default_rng([619,k]);R=np.stack([np.linalg.qr(rng.normal(size=(8,2)))[0] for _ in range(8)])
    C=np.eye(64);x=z[1:]-base
    pred=np.broadcast_to(base[:,None,None],(len(x),2,5,8,8)).copy()
    for t in range(0,len(x),128):
        a=x[t:t+128];w,P=mappings(C,R);eq(P[:,2],R)
        seen=(m[t:t+128,None,:4]==np.arange(8)[:,None]).any(-1)
        den=np.zeros((len(a),2,8))
        for i in range(8):
            B=C[8*i:8*i+8];G=B[:,8*i:8*i+8]
            Y=B.reshape(8,8,8)[:,(i+np.arange(1,4))%8].reshape(8,24)
            U=P[i,0]
            eq(U.T@G@U,np.eye(2))
            eq(np.linalg.norm(U.T@Y)**2,np.linalg.eigvalsh(Y.T@np.linalg.solve(G,Y))[-2:].sum())
            V=P[i,1];eq(np.trace(V.T@G@V),np.linalg.eigvalsh(G)[-2:].sum())
            for h,Q in enumerate([*P[i],np.eye(8)]):
                coef=np.linalg.inv(Q.T@G@Q)@(Q.T@B)
                adjust=(a[:,i]@Q@coef).reshape(-1,8,8)*seen[:,i,None,None]
                for u in range(1,8):
                    j=(i+u)%8;s=int(u>=4)
                    pred[t:t+len(a),s,h,j]+=adjust[:,j]
                    if h==0:den[:,s,j]+=seen[:,i]
        block=pred[t:t+len(a)];block[:]=block[:,:,4:]+(block-block[:,:,4:])/den[:,:,None,:,None].clip(1)
        for r in row['samples']:
            if t<=r['t']<t+len(a):
                l=r['t'];j=r['j'];v=m[l,:4]
                for key,value in dict(seen=z[l+1,v],v=v,prev=z[l],base=base[l],target=z[l+1,j],pred=pred[l,:,:,j],codes=(x[l,v,None,None,:]@P[v]).squeeze(2)).items():eq(r[key],value)
        h=a.reshape(-1,64);C+=h.T@h
    val=((pred-z[1:,None,None])**2).mean(-1)
    loss=np.stack([val[np.arange(len(x)),:,:,j] for j in m[:,4:].T]).mean(0)
    eq(loss,scores[offset:offset+len(x)]);offset+=len(x)
    eq([loss[g].mean(0) for g in groups],row['cost'])
    if k==12:eq([loss[g].reshape(12,1024,2,5).mean(1) for g in groups],row['windows'])
    for g,(first,worst) in zip(groups,zip(row['samples'][::2],row['samples'][1::2])):
        assert first['t']==g[0] and worst['t']==g[(loss[g,1,0]-loss[g,1,4]).argmax()]
        for r in first,worst:
            t=r['t'];assert r['j'] in m[t,4:]
assert offset==len(scores)
print('619 checked every message objective, score and sample')
