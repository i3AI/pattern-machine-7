from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-7)
rows=json.loads((here/'results.json').read_text())
for r in rows:
    k=r['seed'];d=r['d'];obs,y=data(k,d);t=np.arange(N)
    cost,A,s,X,order,reserve,E=look(obs,y,k)
    f,b,c,h,sub,w,z,links=E
    check(f+w*(sub-f),b)
    v=obs[1:];loss=(v-y)**2
    check(X,np.stack([np.ones_like(v),v**2,f**2,(v-f)**2,b**2,(v-b)**2,(f-b)**2],2))
    for j in [0,1]:
        x=X.copy()
        if j:x[:,:,4:]=0
        u=x[t,A[:,j]];target=loss[t,A[:,j]]
        g=np.cumsum(u[:,:,None]*u[:,None,:],0)+np.eye(7)
        a=np.cumsum(u*target[:,None],0)
        beta=np.linalg.solve(g,a[:,:,None])[:,:,0]
        check(np.einsum('ti,tji->tj',beta[:-1],x[1:]),s[1:,j]);check(s[0,j],0)
        for i in (72,4096,16777):
            fit=np.linalg.lstsq(np.vstack([u[:i],np.eye(7)]),np.r_[target[:i],np.zeros(7)],rcond=None)[0]
            check(x[i]@fit,s[i,j])
    hist=s[:-1,2].copy();j=A[:-1,5]
    hist[t[:-1],j]=(7*hist[t[:-1],j]+loss[t[:-1],j])/8;check(s[1:,2],hist)
    for i,a in enumerate([s[:,0],s[:,1],X[:,:,3],X[:,:,5],X[:,:,6],s[:,2]]):
        check(A[reserve,i],order[reserve,0]);q=np.where(~reserve)[0]
        check(a[q,A[q,i]],a[q].max(1))
    check(A[:,6],order[:,0]);check(loss[t,A[:,7]],loss.max(1));check(A[:,8],-1)
    for j in range(9):
        corrected=v.copy()
        if j!=8:corrected[t,A[:,j]]=y[t,A[:,j]]
        check(((corrected-y)**2).mean(1),cost[:,j])
    chunks=np.arange(N).reshape(3,8192)[:,4096:]
    for j,ids in enumerate([chunks.flatten(),*chunks,t[:512]]):
        check(cost[ids].mean(0),r['cost'][j]);check((A[ids]!=A[ids,0:1]).mean(0),r['diff'][j])
    for e in r['samples']:
        i=e['t'];l=i//8
        for key,val in [('prev',obs[i]),('obs',v[i]),('target',y[i]),('act',A[i]),('scores',s[i]),('features',X[i]),('cost',cost[i]),('order',order[i]),('fast',f[i]),('ret',b[i]),('code',c[l]),('high',h[l]),('sub',sub[i]),('w',w[i]),('z',z[i]),('link',links[i])]:check(e[key],val)
        if e['nextc'] is not None:check(e['nextc'],c[l+1])
        assert reserve[i]==e['random']
idx=np.random.default_rng([523,2]).integers(0,16,(50000,16))
for d,s in enumerate(json.loads((here/'estimates.json').read_text())):
    a=rows[d*16:d*16+16];c=np.array([r['cost'] for r in a]);check(s['cost'],c.mean(0));check(s['diff'],np.mean([r['diff'] for r in a],0))
    for l,j,b in np.ndindex(5,9,9):
        v=c[:,l,b];g=100*(v-c[:,l,j])/v
        check(s['effects'][l][j][b],[g.mean(),*np.percentile(g[idx].mean(1),[2.5,97.5]),sum(g>0),min(g),g.argmin()])
print('prefix ridge predictions, selected-only feedback, corrected outcomes, examples and paired estimates verified')
