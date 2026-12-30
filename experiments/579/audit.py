from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-6)
def memory(x,r):
    return np.column_stack([np.convolve(np.r_[0.,u[:-1]],np.sqrt(1-r*r)*r**np.arange(len(x)))[:len(x)] for u in x.T])
def fit2(x,y):
    return np.linalg.lstsq(np.vstack([x,np.sqrt(1.1)*np.eye(x.shape[1])]),np.vstack([y,np.zeros((x.shape[1],y.shape[1]))]),rcond=None)[0]
def top(m):return np.linalg.eigh(m.T@m)[1][:,-8:]
for row in rows:
    d=row['d'];k=row['seed']
    A,B,U,V,z,random,qs=world(k,d)
    rng=np.random.default_rng([579,k,d]);start=rng.choice([-1,1],2*d-8)
    eq(start,z[0]);eq(z[1:]!=z[:-1],rng.random(z[1:].shape)<.3)
    eq(A,z[:,:d]@np.linalg.qr(rng.normal(size=(d,d)))[0]+(A-z[:,:d]@U))
    eq(V,np.linalg.qr(rng.normal(size=(d,d)))[0])
    eq(A,z[:,:d]@U+rng.normal(0,.15,A.shape));eq(B,z[:,[*range(8),*range(d,2*d-8)]]@V+rng.normal(0,.15,B.shape))
    aa=fit2(A[:2047],A[1:2048]);ba=fit2(B[:2048],A[:2048]);ab=fit2(A[:2048],B[:2048]);off=fit2(B[:1920],A[128:2048])
    h=2112
    for name,val in dict(A=A[h],B=B[h],ab=A[h]@ab,ba=B[h]@ba,off=B[h]@off,selfmap=A[h]@aa,nextA=A[h+1]).items():eq(row['view'][name],val)
    I=slice(2048,3072)
    eq(row['viewscores'],[np.square(x[I]@m-y[I]).mean() for x,m,y in [(A,ab,B),(B,ba,A),(B,off,A)]])
    bases=[top(ba),top(aa),random,top(off),np.eye(d)]
    eq(row['overlap'],[np.trace(U[:8]@P@P.T@U[:8].T)/8 for P in bases])
    codes=[]
    for j,P in enumerate(bases+[U[:8].T]):
        R=V[:8].T if j==5 else (off if j==3 else ba)@P
        codes.append(np.vstack([A[2048:3072]@P,B[3072:3584]@R,A[3584:]@P]))
    for j,(Q,a,noise) in enumerate(qs):
        r=[.6,.94][j];t=2048+512*j
        drives=z[t:,4*j:4*j+4]
        y=np.einsum('ij,jk,ik->i',drives,Q,memory(drives,r))*.5
        task=row['tasks'][j];eq(task['observed'],a*y[:192]+noise)
        start=2816-t
        assert y.var()>.1 and 191+[4,16][j]<=start
        eq(task['target'],y[start:]);pred=np.array(task['pred'])
        for b,code in enumerate(codes):
            u=code[t-2048:];v=memory(u,r)
            F=np.c_[u,v,np.einsum('ij,ik->ijk',u,v).reshape(len(u),-1)]
            X=F[:192];ytrain=y[:192]+noise*a
            w=np.linalg.solve(X.T@X+1.1*np.eye(X.shape[1]),X.T@ytrain) if b!=4 else X.T@np.linalg.solve(X@X.T+1.1*np.eye(192),ytrain)
            eq(F[start:]@w,pred[:,b])
            for e in task['samples']:
                l=e['t'];eq(e['target'],y[l-t]);eq(e['pred'],pred[l-2816]);eq(e['input'],(B if 3072<=l<3584 else A)[l])
                M=np.array([e['current'][b],e['past'][b]]);N=np.array([u[l-t],v[l-t]])
                eq(M@M.T,N@N.T)
        eq(pred[:,-1],0)
        for l,idx in enumerate([slice(0,256),slice(256,768),slice(768,None)]):
            P=pred[idx];Y=y[start:,None][idx];h=6*j+2*l
            eq(row['cost'][h],np.square(P-Y).mean(0));eq(row['cost'][h+1],(abs(Y)-Y*np.where(P<0,-1,1)).mean(0))
    assert row['win']==[row['cost'][h][0]<row['cost'][h][1] for h in (2,8)]
draw=np.random.default_rng([579,2]).choice(12,(50000,12))
for i,o in enumerate(stats):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]]);eq(a.mean(0),o['cost'])
    for h,j in enumerate([0,1,4,5]):
        d=a-a[:,:,j,None];lo,hi=np.quantile(d[draw].mean(1),[.025,.975],axis=0)
        eq(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1),o['effects'][h])
print('Rebuilt signed streams, projections, real-valued traces, explicit products, choices and summaries')
