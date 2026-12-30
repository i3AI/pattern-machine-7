from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def fit(x,y):
    return np.linalg.lstsq(np.vstack([x,np.eye(9)]),np.vstack([y,np.zeros((9,y.shape[1]))]),rcond=None)[0]
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    original,Y=world(k,range(4))
    for stable,arm in zip([(3,),(0,),(),range(4)],r['conditions']):
        x,y=world(k,stable);check(y,Y)
        for i,v in enumerate(x):
            changed=np.any(v!=original[i],1)
            assert np.array_equal(np.flatnonzero(changed),[] if i in stable else np.arange(6144,9216))
        m,t,pairs,streams=paths(x);check(t,arm['sent'])
        assert len(t)==768 and min(np.diff(t))>0
        for j,((a,u),(b,v),(_,out),h) in enumerate(pairs):
            assert len(a)==len(b)==(1536 if j%4==2 else 3072)
            X=np.column_stack([np.ones(len(a)),u])
            idx=a.searchsorted(b-h,'right')-1
            for q in [0,a.searchsorted(6144)-1,a.searchsorted(8800),len(a)-1]:
                valid=(idx>=0)&(b<=min(a[q],6143 if j>=4 else N))
                check(X[q]@fit(X[idx[valid]],v[valid]),out[q])
            for e in arm['samples']:
                s=e['examples'][j];l=b.searchsorted(s['target_t']);q=idx[l]
                assert a[q]==s['t'] and b[l]==s['target_t']
                check(s['x'],u[q]);check(s['y'],v[l]);check(s['out'],out[q])
        for j,(a,u) in enumerate(streams):
            z=a.searchsorted(t);check(a[z],t)
            v=np.repeat(np.vstack([np.zeros(8),u[z]]),np.diff(np.r_[0,t,N]),axis=0)
            check(m[:,j],v)
            X=np.column_stack([np.ones(N),v]);p=X@fit(X[4096:4352],y[4096:4352])
            for l,(a,b) in enumerate(windows):check(((p[a:b]-y[a:b])**2).mean(),arm['cost'][l][j])
            for e in arm['samples']:
                i=e['t'];check(v[i],e['msg'][j]);check(p[i],e['out'][j]);check(y[i],e['target'])
c=np.array([[a['cost'] for a in r['conditions']] for r in rows])
z=json.loads((here/'estimates.json').read_text());check(z['cost'],c.mean(0))
idx=np.random.default_rng([512,2]).integers(0,24,(50000,24))
for i,l,j in np.ndindex(4,5,6):
    v=c[:,i,l,j]
    for key,d in [('effects',(v-c[:,0,l,0])/v),('skill',1-v/c[:,i,l,5])]:
        d=d*100;check(z[key][i][l][j],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified 96 paths, least squares, schedules, examples and intervals')
