from run import *
rows=json.loads((here/'results.json').read_text())
stats=json.loads((here/'estimates.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)
def solve(X,Y):
    n=len(X);w=.9**np.arange(n-1,-1,-1)[:,None]
    return np.linalg.solve(X.T@(w*X)+np.eye(X.shape[1])*(.1+.9**n),X.T@(w*Y))
for key,a in estimate(rows).items():check(a,stats[key])
for r in rows:
    Y,test,m=world(r['seed'],r['d'])
    assert np.all(m.sum(0)==1)
    z,W=teach(Y[2])
    for h,i in [(1,0),(3,1)]:
        X=pair(Y[2])
        check(solve(X[1:-h],Y[2,h+1:]),W[:,16*i:16*i+16])
        for t in (64,129,511,1023):
            a=X[t]@solve(X[1:t-h+1],Y[2,h+1:t+1])
            check(a.reshape(4,4).mean(1),z[0,t,4*i:4*i+4])
    T,R,w=train(Y[2],np.where(m[:,:,None],Y[:2],999.),m)
    for l,(j,h,x,truth,a,p,target,w0) in enumerate(evaluate(Y,test,m)):
        u=1-j
        ids=np.where(m[u]&(np.arange(1024)%64!=0))[0]
        ii=np.flatnonzero(m[j]&(np.arange(1024)%64>0)&(np.arange(1024)%64+h<64))
        assert not np.intersect1d(ii,ids).size
        for b in (0,1):
            check(T[u,b],solve(small(pair(Y[u]))[ids],z[b,ids]))
            check(R[j,l%2,b],solve(z[b,ii],Y[j,ii+h]))
        masked=test.copy();masked[[j,2]]=np.nan
        source=small(pair(masked[u]))[times]
        for v,b in zip(compose(source,T[u],R[j,l%2]),[a,p[:2],p[2:4]]):check(v,b)
        check(source@solve(small(pair(Y[u]))[ii],Y[j,ii+h]),p[6])
        check(((p-target)**2).mean(2).T,r['values'][l])
        check(np.stack([((truth-a)**2).mean((1,2)),(truth**2).mean((1,2))]),r['mid'][l])
        for e in r['samples'][3*l:3*l+3]:
            t=e['t'];i=t-64
            for key,value in [('src',test[u,t-1:t+1]),('z',truth[:,i]),('a',a[:,i]),('out',p[:,i]),('target',target[i]),('local',(x[i]@w).reshape(2,16)),('actual',test[2,[t+1,t+3]])]:check(e[key],value)
    check(np.mean(r['values'],1),r['cost'])
print('All independent link refits, disjoint training, absent-view invariance, examples and summaries verified')

