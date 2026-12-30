from run import *
from pm7.integrated.r620.trust import forecast,mappings
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def check(k,insert):
    z,perm,m,g=data(k,insert)
    raw,_,old,periods=data(k,False)
    if insert:
        eq(np.delete(z,np.s_[2688:19072],axis=0),raw)
        eq(np.delete(m,np.s_[2688:19072],axis=0),old)
        for a,b in zip(g,periods):eq(a-16384,b)
        for i,h in enumerate(g[6:]):eq(h+1-2688,np.arange(8192+i*4096,12288+i*4096))
    assert len(m)==len(z)-1
    eq(np.sort(m),np.tile(np.arange(8),(len(m),1)))
    p,w,c=map(np.stack,zip(*stream(z,perm,m)))
    err=((p-z[1:,None])**2).mean(-1)
    loss=err[np.arange(len(m))[:,None],:,m[:,4:]].mean(1)
    wt=w[np.arange(len(m))[:,None],m[:,4:]].mean(1)
    assert w.min()>=-1e-10 and w.sum(-1).max()<=1+1e-10
    d=p[:,1:3].transpose(0,2,1,3)-p[:,3,:,None]
    eq(p[:,0],p[:,3]+(d*w[...,None]).sum(2))
    eq(p[:,4],p[:,1:3].mean(1))
    x=z[1:]-p[:,3]
    visible=(np.arange(8)[:,None]==m[:,None,:4]).any(-1)
    # KKT condition for a convex quadratic on the triangle: no descent to any vertex.
    G=np.zeros((8,2,2));h=np.zeros((8,2))
    for t in range(len(x)):
        grad=w[t]+(G@w[t,:,:,None])[...,0]-h
        assert np.min(np.minimum(0,grad.min(1))-(grad*w[t]).sum(1))>-1e-7
        a=d[t]*(~visible[t,:,None,None])
        G=.99*G+a@a.transpose(0,2,1)
        h=.99*h+(a@x[t,:,:,None])[...,0]
    if k in (0,11):
        C=np.eye(64)
        for t in range(0,len(x),128):
            a=x[t:t+128];v=m[t:t+128,:4]
            _,P=mappings(C,np.eye(8,2)[None].repeat(8,0))
            codes=(a[:,:,None,:]@P[:,0]).squeeze(2)
            eq(c[t:t+128],codes[np.arange(len(a))[:,None],v])
            pred=np.zeros((len(a),64))
            for i in range(8):
                V=P[i,0];B=C[8*i:8*i+8]
                D=np.linalg.solve(V.T@B[:,8*i:8*i+8]@V,V.T@B)
                pred+=(codes[:,i]@D)*visible[t:t+128,i,None]/4
            eq(pred.reshape(-1,8,8),d[t:t+128,:,1])
            for y in a:C+=np.outer(y,y)
        cut=801
        alt=z[:cut+2].copy();alt[-1,m[cut,4:]]+=19
        other=list(stream(alt,perm,m[:cut+1]))[-1]
        eq(other[0],p[cut]);eq(other[1],w[cut]);eq(other[2],c[cut])
    return loss,wt,g,p,z,m,w,c
def audit():
    rows=json.loads((here/'results.json').read_text())
    scores=np.load(here/'scores.npy')
    offset=0
    for l,r in enumerate(rows):
        assert (l//2,bool(l%2))==(r['k'],r['insert'])
        loss,wt,g,p,z,m,w,c=check(l//2,bool(l%2))
        eq(loss,scores[offset:offset+len(m)]);offset+=len(m)
        eq([loss[i].mean(0) for i in g],r['cost'])
        eq([wt[i].mean(0) for i in g],r['trust'])
        eq([loss[i].reshape(4,1024,5).mean(1) for i in g[6:]],r['windows'])
        eq([loss[i,0].mean()<loss[i,3].mean() for i in g],r['win'])
        for ids,(first,worst) in zip(g,zip(r['samples'][::2],r['samples'][1::2])):
            assert first['t']==ids[0] and worst['t']==ids[(loss[ids,0]-loss[ids,3]).argmax()]
            for a in first,worst:
                t=a['t'];j=a['j'];v=m[t,:4];assert j in m[t,4:]
                for key,val in dict(v=v,seen=z[t+1,v],prev=z[t],pred=p[t,:,j],target=z[t+1,j],weights=w[t,j],codes=c[t]).items():eq(a[key],val)
        print(l,flush=True)
    assert offset==len(scores)
if __name__=='__main__':audit()
