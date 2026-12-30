from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def fit(x,y):
    return np.linalg.lstsq(np.vstack([x,np.eye(x.shape[1])]),np.vstack([y,np.zeros((x.shape[1],y.shape[1]))]),rcond=None)[0]
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,y=world(k)
    seen=mask(k,9);other=mask(k,10)
    m,age,gates,lo=network(x,seen,other)
    for i,b in enumerate(seen.reshape(-1,512)):
        gap=np.flatnonzero(~b)
        assert gap[0]>=16 and min(np.diff(gap))==max(np.diff(gap))==1
        assert len(gap) in ([16,48,96,128] if i<48 else [32,80,160,224])
    altered=x[0].copy();altered[~seen]+=123
    check(m,network([altered,*x[1:]],seen,other)[0])
    for j in range(3):
        t=np.arange(0,N,4);X=np.column_stack([np.ones(len(t)),x[j+1][t]])
        for i in [0,1024,6144,8000]:
            ix=(t+2<=t[i])&seen[t+2]
            check(X[i]@fit(X[ix],x[0][t[ix]+2]),lo[i,j*8:j*8+8])
    t=np.arange(N)
    def last(b):
        u=t[b];return u[u.searchsorted(t,'right')-1]
    check(age,t-last(seen));f=t-last(other)
    check(gates[:,2],f/(16+f))
    z=lo[::4].reshape(-1,3,8).mean(1)[t//16]
    for j in range(7):
        remote=[z,z,z,z,np.zeros_like(z),x[1][t//16*16],np.zeros_like(z)][j]
        a=age/(16+age)
        g=[a,~seen,f/(16+f),np.zeros(N),a,a,np.zeros(N)][j]
        check(g,gates[:,j])
        base=np.column_stack([x[0][last(seen)],remote])
        v=np.column_stack([base,base*g[:,None]])
        check(v,m[:,j]);X=np.column_stack([np.ones(N),v]);p=X@fit(X[8192:24576],y[8192:24576])
        for i in range(2):
            period=(t>=24584)&(seen==i)
            check(((p-y)[period]**2).reshape(-1,3,2).mean((0,2)),np.array(r['cost'])[i,j])
        for e in r['examples']:
            i=e['t'];q=e['clock'];assert q==i//16*16
            check(e['raw'],np.column_stack(x[1:])[q]);check(e['lower'],lo[q//4]);check(e['gates'],gates[i])
            assert e['age']==age[i] and e['available']==seen[q+2]
            check(e['lowTarget'],x[0][q+2])
            check(e['out'][j],p[i]);check(e['msg'][j],v[i]);check(e['target'],y[i])
c=np.array([r['cost'] for r in rows])
z=json.loads((here/'estimates.json').read_text());check(z['cost'],c.mean(0))
idx=np.random.default_rng([515,2]).integers(0,24,(50000,24))
for i,l,j,b in np.ndindex(2,3,7,7):
    v=c[:,i,b,l];d=100*(v-c[:,i,j,l])/v
    check(z['effects'][i][l][j][b],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified 24 networks and all observed outcomes, examples and intervals')


