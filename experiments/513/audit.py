from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def fit(x,y):
    return np.linalg.lstsq(np.vstack([x,np.eye(9)]),np.vstack([y,np.zeros((9,y.shape[1]))]),rcond=None)[0]
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,y=world(k)
    m,t,pairs,streams=levels(x);check(t,r['sent'])
    assert len(t)==2048 and min(np.diff(t))>0
    for j,((a,u),(b,v),(_,out),h) in enumerate(pairs):
        assert len(a)==len(b)==(4096 if j==2 else 8192)
        X=np.column_stack([np.ones(len(a)),u])
        idx=a.searchsorted(b-h,'right')-1
        for q in [0,a.searchsorted(6144)-1,a.searchsorted(8800),len(a)-1]:
            valid=(idx>=0)&(b<=a[q])
            check(X[q]@fit(X[idx[valid]],v[valid]),out[q])
        for e in r['examples']:
            s=e['pairs'][j];l=b.searchsorted(s['target_t']);q=idx[l]
            assert a[q]==s['t'] and b[l]==s['target_t']
            check(s['x'],u[q]);check(s['y'],v[l]);check(s['out'],out[q])
    for j,(a,u) in enumerate(streams):
        z=a.searchsorted(t);check(a[z],t)
        v=np.repeat(np.vstack([np.zeros(8),u[z]]),np.diff(np.r_[0,t,N]),axis=0)
        check(m[:,j],v)
        X=np.column_stack([np.ones(N),v])
        for l,size in enumerate(sizes):
            b=slice(24576-size,24576)
            p=X@fit(X[b],y[b])
            for h in range(3):
                diff=(p-y)[24584:,2*h:2*h+2]
                check((diff**2).mean(),r['cost'][l][j][h])
            for e in r['examples']:
                i=e['t'];check(v[i],e['msg'][j]);check(p[i],e['out'][l][j]);check(y[i],e['target'])
c=np.array([r['cost'] for r in rows])
z=json.loads((here/'estimates.json').read_text());check(z['cost'],c.mean(0))
idx=np.random.default_rng([513,2]).integers(0,24,(50000,24))
for i,l,j,b in np.ndindex(3,3,5,5):
    v=c[:,i,b,l];d=100*(v-c[:,i,j,l])/v
    check(z['effects'][i][l][j][b],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified 24 networks and all observed outcomes, examples and intervals')
