from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=2e-7,rtol=1e-6)
def conv(x,r):
    return np.column_stack([np.convolve(np.r_[0.,u[:-1]],np.sqrt(1-r*r)*r**np.arange(len(x)))[:len(x)] for u in x.T])
for row in rows:
    k,d=row['seed'],row['d']
    A,B,U,V,z,qs,R=world(k,d);rng=np.random.default_rng([580,k,d])
    angle=np.clip((np.arange(len(R))-1024)/1280,0,1)[:,None]*np.pi/2
    c=np.cos(angle);s=np.sin(angle)
    eq(R[:,::2],B[:,::2]*c-B[:,1::2]*s);eq(R[:,1::2],B[:,::2]*s+B[:,1::2]*c)
    X=np.zeros((5,4096,8));prev=None;over=[]
    for t,P,S in maps(A[:3072],R[:3072]):
        a=A[max(t-512,0):t];b=R[max(t-512,0):t]
        W=np.linalg.lstsq(np.vstack([b,np.sqrt(1.1)*np.eye(d)]),np.vstack([a,np.zeros((d,d))]),rcond=None)[0]
        if t==64:initial=P[1];oldW=W;prev=initial
        eq(P[2],initial);eq(P[3],initial)
        for l in [0,1]:
            eq(P[l].T@P[l],np.eye(8))
            eq(np.linalg.norm(W@P[l])**2,np.linalg.eigvalsh(W.T@W)[-8:].sum())
        eq(P[0]@P[0].T,P[1]@P[1].T)
        eq(np.trace(P[0].T@prev),np.linalg.svd(P[1].T@prev,compute_uv=False).sum())
        prev=P[0]
        for l in range(4):eq(S[l],(oldW if l==3 else W)@P[l])
        over.append([np.trace(U[:8]@p@p.T@U[:8].T)/8 for p in P])
        if t<3072:X[:4,t:t+32]=A[t:t+32]@P
    eq(over,row['overlap'])
    for name,val in dict(A=A[3300],B=R[3300],old=R[3300]@oldW,new=R[3300]@W).items():eq(row['view'][name],val)
    X[:4,3072:]=A[3072:]@P;X[4]=A@U[:8].T
    I=slice(3072,3584);true=X[:,I].copy();X[:4,I]=R[I]@S
    X[4,I]=np.stack([R[I,1::2],-R[I,::2]],-1).reshape(-1,d)@V[:8].T
    eq(np.square(true-X[:,I]).mean((1,2)),row['translation'])
    if k==0:
        for (_,p,b),(_,p0,b0) in zip(maps(A[:3072],R[:3072]),maps(A[:1024],R[:1024])):
            eq(p,p0);eq(b,b0)
    for j,t in enumerate([64,512]):
        rate=[.6,.94][j];delay=[4,16][j];u=z[t:,4*j:4*j+4]
        y=np.einsum('ij,jk,ik->i',u,qs[j][0],conv(u,rate))*.5
        task=row['tasks'][j];eq(y,task['target']);assert y.var()>.1
        signs=rng.choice([-1,1],3072-t);teach=y[:len(signs)]+signs*rng.normal(0,.15,len(signs))
        pred=np.array(task['pred']);eq(pred[:,-1],0)
        for l,x in enumerate(X[:,t:]):
            v=conv(x,rate);F=np.c_[x,v,np.einsum('ij,ik->ijk',x,v).reshape(len(x),-1)]
            for h in range(0,len(x),32):
                ids=np.flatnonzero(np.arange(len(signs))+delay<=h)
                Z=F[ids]
                w=np.linalg.solve(Z.T@Z+1.1*np.eye(80),Z.T@teach[ids])
                eq(F[h:h+32]@w,pred[h:h+32,l])
            for e in task['samples']:
                h=e['t'];eq(e['input'],(R if 3072<=h<3584 else A)[h]);eq(e['current'][l],x[h-t]);eq(e['past'][l],v[h-t]);eq(e['target'],y[h-t]);eq(e['pred'],pred[h-t])
        if k==0:
            alt=teach.copy();alt[512:]*=-1
            eq(read(X[0,t:],rate,alt,delay)[0][:512+delay],pred[:512+delay,0])
        for b,(lo,hi) in enumerate(spans):
            Y=y[lo-t:hi-t,None];a=pred[lo-t:hi-t];i=10*j+2*b
            eq(np.square(a-Y).mean(0),row['cost'][i])
            eq((abs(Y)-Y*np.where(a>=0,1,-1)).mean(0),row['cost'][i+1])
    assert row['win']==[row['cost'][i][0]<row['cost'][i][1] for i in (6,16)]
draw=np.random.default_rng([580,2]).choice(12,(50000,12))
for i,o in enumerate(stats):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]]);eq(a.mean(0),o['cost'])
    for h,j in enumerate([0,1,2,4]):
        d=a-a[:,:,j,None];lo,hi=np.quantile(d[draw].mean(1),[.025,.975],axis=0)
        eq(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1),o['effects'][h])
print('Verified all sliding fits, orientation optimum, causal prefixes, rotated coordinates, both readers, examples and scores')
