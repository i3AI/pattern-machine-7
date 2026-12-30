from run import *
from pm7.integrated.r473.clock import Clock
R=load(474);assert [r['seed'] for r in R]==list(range(43200,43220))
def renew(ds,age):
    d=np.array(ds or [1]);first=d[d>=age]-age+1
    if len(first)==0:first=np.array([1])
    pm=np.zeros((12,12));pm[0,0]=1
    for h in range(1,12):
        for length,n in zip(*np.unique(d,return_counts=True)):
            if length>h:pm[h,0]+=n/len(d)
            else:pm[h,1:]+=n/len(d)*pm[h-length,:11]
    ans=np.zeros((3,12))
    for j,h in enumerate(H):
        ans[j,0]=(first>h).mean()
        if min(first)<=h:ans[j,1:]=pm[h-first[first<=h],:11].sum(0)/len(first)
    return ans
for z,r in zip(load(470),R):
    s,d=world(z['seed']);ix=np.repeat(np.arange(145),d)
    assert np.array_equal(d,r['dur']) and np.array_equal(s,r['signal'])
    I=np.flatnonzero((ix>=8)&(ix<144));assert np.array_equal(I,r['I'])
    pred=np.array(r['pred']);p=np.array(r['prob']);assert np.allclose(p.sum(2),1) and p.min()>-1e-12
    reader=Clock(z['banks'][2]);g=[];outs=[];t=0
    X=np.stack([s[i-7:i+1].ravel() for i in range(7,len(s))])
    moments=[np.eye(64),np.eye(64)];terms=[np.zeros((64,8)),np.zeros((64,8))]
    for i,x in enumerate(s[:I[-1]+1]):
        first=reader.step(x)
        if reader.n==1:g.append(i)
        w=np.zeros((8,8))
        if len(g)>=3:
            a,b,c=g[-3:]
            u=s[a:b].mean(0);v=s[b:c].mean(0);avg=s[c:i+1].mean(0)
            w=reader.bank[(((u@reader.bank-v)**2).sum(1)+((v@reader.bank-avg)**2).sum(1)).argmin()]
        outs.append(np.array([reader.avg@np.linalg.matrix_power(w,j) for j in range(12)]))
        for k,h in enumerate([2,6]):
            if i>=h+7:
                q=X[i-h-7];moments[k]+=np.outer(q,q);terms[k]+=np.outer(q,x)
        if i<I[0]:continue
        out=outs[-1]
        assert np.allclose(p[t],renew(np.diff(g[-25:]).tolist(),i-g[-1]+1))
        for k,h in enumerate(H):
            b=pred[t,k];f=p[t,k]
            assert np.allclose(b[[0,3,4,5,6,7]],[f@out,first,out[[0,1,2][k]],out[f.argmax()],out[0],out[ix[i+h]-ix[i]]])
            h=min(h,6);j=min(k,1)
            start=max(0,i-h-63)
            T=np.array(outs[start:i-h+1]).transpose(0,2,1).reshape(-1,12)
            Y=s[start+h:i+1].ravel()
            assert np.allclose(b[1],np.linalg.solve(T.T@T+np.eye(12),T.T@Y)@out)
            assert np.allclose(b[2],X[i-7]@np.linalg.solve(moments[j],terms[j]),atol=1e-7)
        t+=1
    assert np.isclose(r['event'],np.mean((s[np.cumsum(d)[ix[I]]]-pred[:,0,3])**2))
    err=np.stack([np.square(pred[:,k]-s[I+h,None]).mean(2) for k,h in enumerate(H)],1)
    m=err.mean(0);a=err[:,:2].mean((0,1));ids=ix[I]
    early=[(ids//8)==k for k in (6,12)]
    e=np.stack([err[mask,:2].mean((0,1)) for mask in [*early,early[0]|early[1]]])
    assert np.allclose(m,r['means']) and np.allclose(e,r['early'])
    for k,label in enumerate(['count','blend']):
        tests=[a[k]/min(a[3:7])<=.9,a[k]<=1.05*a[2]+.005,e[2,k]<=1.2*e[2,2]+.01]
        assert tests==r['tests'][k] and all(tests)==r[label]
    assert [r['long'],r['extra'],r['future']]==[m[2,0]/min(m[2,3:7])<=.9,a[0]<=.95*a[1],a[7]<=.9*min(a[3:7])]
for k in ['count','blend','long','extra','future']:print(k,sum(q[k] for q in R),[q['seed']-43200 for q in R if not q[k]])
for k in ['means','early','event','tests']:
    a=np.array([q[k] for q in R]);print(k,a.mean(0).round(4),a.std(0,ddof=1).round(4))
