from run import *
R=load(473);assert [r['seed'] for r in R]==list(range(43200,43220))
slices=[]
for z,q in zip(load(470),R):
    s,d=world(q['seed']);assert np.array_equal(q['signal'],s) and np.array_equal(d,q['dur'])
    p=np.array(q['pred']);starts=np.r_[0,np.cumsum(d)[:-1]]
    bank=np.stack([np.zeros((8,8)),*z['banks'][2]])
    flags=[];groups=[[],[],[],[]];U=np.eye(64);V=np.zeros((64,8))
    for i,x in enumerate(s):
        fresh=i==0 or np.linalg.norm(x-s[flags[-1]:i].mean(0))**2/(.04*(1+1/(i-flags[-1])))>24
        if fresh:flags.append(i)
        for g,j,start in zip(groups,[0,1,2,6],[fresh,i%6==0,True,i in starts]):
            if start:g.append(i)
            avg=s[g[-1]:i+1].mean(0)
            out=np.zeros(8)
            if len(g)>=3:
                a,b,c=g[-3:]
                u=s[a:b].mean(0);v=s[b:c].mean(0)
                k=(((u@bank-v)**2).sum(1)+((v@bank-avg)**2).sum(1)).argmin()
                out=avg@bank[k]
            assert np.allclose(out,p[i,j])
            if j==0:
                assert np.allclose(avg,p[i,3])
                if start:
                    m=np.array([s[a:b].mean(0) for a,b in zip(g[-34:-1],g[-33:] if len(g)>=34 else g[1:])])
                    local=np.linalg.solve(m[:-1].T@m[:-1]+.032*np.eye(8),m[:-1].T@m[1:]) if len(m)>1 else np.zeros((8,8))
                assert np.allclose(avg@local,p[i,4])
        if i>=13:
            a=s[i-13:i-5].ravel();U+=np.outer(a,a);V+=np.outer(a,x)
        if i>=7:assert np.allclose(s[i-7:i+1].ravel()@np.linalg.solve(U,V),p[i,5],atol=1e-7)
    assert np.array_equal(np.flatnonzero(q['flags']),flags)
    assert len(set(flags)-set(starts))==q['extra'] and len(set(starts)-set(flags))==q['miss']
    rows=[];bins=[]
    for e in range(4,95):
        for i in range(starts[e],starts[e+1]):
            rows.append([np.mean((p[i]-s[k])**2,1) for k in (i+6,starts[e+1])])
            bins.append([d[e]<=5,any(a<=e<a+4 for a in [25,49,73])])
    m=np.mean(rows,0);assert np.allclose(m,q['means'])
    slices.append([np.array(rows)[a].mean(0) for col in np.array(bins).T for a in (col,~col)])
    for j,clock,passed in [(0,'clock','passed'),(6,'toldclock','told')]:
        t=[m[i,j]/m[i,k]<=f for ks,f in [(range(1,4),.85),(range(4,6),.9)] for i in range(2) for k in ks]
        if j==0:assert t==q['tests']
        assert all(t[:6])==q[clock] and all(t)==q[passed]
m=np.array([q['means'] for q in R])
print(m.mean(0).round(4),m.std(0,ddof=1).round(4))
for key in ['clock','passed','toldclock','told']:print(key,[q['seed'] for q in R if not q[key]])
print('extra miss',*[sum(q[k] for q in R) for k in ['extra','miss']])
print('short long early rest',np.mean(slices,0).round(4))
print('failed by gate',np.sum(~np.array([q['tests'] for q in R]),0))
