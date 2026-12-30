from run import *
def check(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-8)
def direct(y,i,p):
    if i<2:check(p,0);return
    x=np.column_stack([np.ones(i),y[:i]])
    fit=np.linalg.lstsq(np.vstack([x[:-1],np.eye(9)]),np.vstack([y[1:i],np.zeros((9,8))]),rcond=None)[0]
    check(p,x[-1]@fit)
def verify(y,f,s,X,w,reset,saved=False):
    G=np.eye(4);C=np.zeros(4);a=b=0.
    for i in range(len(y)):
        if reset and i%n==0:
            if i==n:g,c=G,C
            G,C=(g,c) if saved and i==2*n else (np.eye(4),np.zeros(4))
            a=b=0.
        u=f[i];v=s[i];d=v-u
        z=np.array([1,a,b,d@d/(v@v+u@u+1e-8)])
        if max(abs(z-X[i]))>1e-8:raise AssertionError(i)
        if abs(w[i]-min(1,max(0,z@np.linalg.solve(G,C))))>1e-7:raise AssertionError(i)
        l=y[i]-u;r=y[i]-v;den=l@l+r@r+1e-8
        a=(l@l-r@r)/den;b=(7*b+a)/8
        design=np.outer(d,z);G=G+design.T@design/den;C=C+design.T@l/den
rows=json.loads((here/'results.json').read_text())
for row in rows:
    y=stream(row['seed'],row['order'])
    p,w,E=apply(y,n);f,s,rf,rs,X,U,V=E
    for i in [0,1,41,n-1,n,n+8,2*n,2*n+23,3*n-1]:
        j=i//n*n
        for u,t,a,b in [(y,i,f,s),(y[j:],i-j,rf,rs)]:
            direct(u,t,a[i]);direct(u.reshape(-1,8,8).mean(1),t//8,b[i])
    for a,b,z,j in [(f,s,X,0),(f,s,U,1),(f,s,U,6),(rf,rs,V,7)]:
        verify(y,a,b,z,w[:,j],j!=0,j==6);check(p[:,j],a*(1-w[:,j,None])+b*w[:,j,None])
    check(p[:,2],f);check(p[:,3],s);check(p[:,4],(f+s)/2);check(w[:,5],(1+X[:,2])/2)
    check(p[:,5],f+w[:,5,None]*(s-f))
    for (a,b),cost in zip(windows,row['cost']):check(cost,((p[a:b]-y[a:b,None])**2).mean((0,2)))
    for e in row['examples']:
        i=e['t'];j=i//8*8
        for key,val in [('prev',y[i-1]),('block',y[j-8:j].mean(0)),('mean',y[j:j+8].mean(0)),('target',y[i]),('out',p[i]),('w',w[i])]:check(e[key],val)
        for a,b in zip(e['extra'],E):check(a,b[i])
idx=np.random.default_rng([516,2]).integers(0,12,(50000,12))
c=np.array([r['cost'] for r in rows]).reshape(2,12,6,8)
z=json.loads((here/'estimates.json').read_text());check(z['cost'],c.mean(1))
for o,i,j in np.ndindex(2,6,8):
    v=c[o,:,i,j];d=100*(v-c[o,:,i,0])/v
    check(z['effects'][o][i][j],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('scale prefixes, stepwise updates, restoration, examples, all costs and intervals verified')
