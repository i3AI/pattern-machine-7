from run import *
rows=json.loads((here/'results.json').read_text())
s=json.loads((here/'estimates.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)
for name,v in estimate(rows).items():check(v,s[name])
def avg(a):return a.reshape(-1,7,4,7,4).mean((2,4)).reshape(-1,49)
def tiles(a):return a.reshape(-1,14,2,14,2).transpose(0,1,3,2,4).reshape(-1,196,4)
def msg(a):
    return a.reshape(-1,14,14,2,4).mean(-1).reshape(-1,7,2,7,2,2).transpose(0,1,3,2,4,5).reshape(-1,49,8)
def fit(X,Y):
    n=len(X);w=.9**np.arange(n-1,-1,-1)[:,None,None]
    A=X.transpose(0,2,1)
    return np.linalg.solve((A@(X*w)).sum(0)+(.1+.9**n)*np.eye(X.shape[2]),(A@(Y*w)).sum(0))
for row in rows:
    k=row['seed'];y,obs,high,r=world(k)
    assert (high.sum(1)==12).all()
    samples={e['t']:e for e in row['samples']}
    inputs=np.repeat(obs[:,None],7,1);values=[]
    for t,F,C,mask,s,a,p,q in run_stream(y,obs,r):
        A=avg((F-obs[t])**2);B=avg(obs[t])
        L=(C-B)**2
        scores=[A[0]+L[0],A[1],A[2]+(B[0]-np.roll(C[2].reshape(7,7),3,1).flatten())**2,L[3],r[t],np.zeros(49),avg((obs[t]-y[t])**2)[0]]
        check(scores,s)
        for j in range(7):
            selected=sorted(range(49),key=lambda i:-scores[j][i])[:8] if j!=5 else []
            check(np.where(mask[j])[0],sorted(selected))
        full=mask.reshape(7,7,7).repeat(4,1).repeat(4,2)
        inputs[t][full]=np.broadcast_to(y[t],a.shape)[full]
        check(inputs[t],a)
        if t%24 in (4,8,12,16):
            values.append([((a-y[t])**2).mean((1,2)),((p-y[t+1])**2).mean((1,2)),((q-avg(y[t+4]))**2).mean(1),high[t,mask[0]].sum()/8*np.ones(7)])
            values[-1][-1]=mask@high[t].astype(float)/8
        if t in samples:
            e=samples[t]
            for key,v in [('f',F),('c',C),('mask',mask),('p',p),('q',q),('next',y[t+1]),('later',avg(y[t+4]).reshape(7,7)),('truth',y[t]),('obs',obs[t])]:check(e[key],v)
            j=(t//24+k)%7
            H=tiles(inputs[:t+1,j])
            X=np.concatenate([H[:-1],H[1:]],2)
            check((X[-1]@fit(X[:-1],H[2:])).clip(0,1),tiles(p[j])[0])
            V=msg(X[1::2]);Z=np.concatenate([V[:-1],V[1:]],2)
            check((Z[-1]@fit(Z[:-2],avg(inputs[8:t+1:2,j])[...,None])).clip(0,1).flatten(),q[j])
    check(values,row['values']);check(aggregate(np.array(values),np.array(row['times']),k),row['cost'])
    if k==0:
        alt=y[:102].copy();alt[100:]=1-alt[100:]
        t,F,C,M,*_=list(run_stream(alt,obs[:102],r[:102]))[-1]
        ref=list(run_stream(y[:102],obs[:102],r[:102]))[-1]
        check(M[:6],ref[3][:6]);check(F,ref[1]);check(C,ref[2])
print('Masks and causal access, acquisitions, independent delayed fits, all costs verified')

