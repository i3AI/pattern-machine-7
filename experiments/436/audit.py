from run import *
R=json.load(open(here/'results.json'));results=[]
for r in R:
    l=np.array(r['log']);v=l[:,3:].reshape(-1,3,4)
    assert r['delta']<1e-10 and np.all(v[:,:,3]<=[28,56,28])
    assert np.all(np.diff(v[:,:2,3],axis=0)>=0)
    divergence=np.flatnonzero(v[:,1,3]>28)
    stop=divergence[0] if len(divergence) else len(v)
    assert np.array_equal(v[:stop,0],v[:stop,1]) and np.array_equal(v[:,0,2],v[:,1,2])
    if len(divergence):assert np.array_equal(v[stop,0,:3],v[stop,1,:3])
    visits=extension(r['seed'])
    assert sorted(j for j,y in visits[10:18])==list(range(8))
    for i,(j,y) in enumerate(visits):
        block=l[l[:,0]==i]
        assert (block[:,1]==j).all() and np.array_equal(block[:,2],np.arange(len(y)))
        for name,ix in [('late',slice(-8,None)),('early',slice(1,4)),('first',0)]:
            val=block[ix,3:];est=val.mean(0) if val.ndim==2 else val
            assert np.allclose(est,np.ravel(r[name][i]))
        for e in r['examples'][3*i:3*i+3]:
            t=e['t']
            for k,row in enumerate(e['models']):
                assert np.allclose(np.array(row['x'])@row['weights'],row['pred']) and np.allclose(row['target'],y[t,0])
                if t:assert np.allclose(row['x'][1:],y[t-1,-1])
                if t>=2:
                    last=y[t-2:t].reshape(-1,8)
                    prev=y[t-3,-1]
                    xx=np.column_stack([np.ones(len(last)),np.vstack([prev,last[:-1]])])
                    w=np.linalg.solve(xx.T@xx+.128*np.eye(9),xx.T@last)
                    assert np.allclose(np.array(row['x'])@w,row['recent'])
    tail=np.array(r['late'])
    new=tail[:8,:,0].mean(0);back=tail[10:18,:,0].mean(0);old=tail[18:,:,0]
    recall=np.array(r['early'])[10:18,:,0].mean(0)
    checks=[max(v[:,1,3])>28,new[1]<=.75*new[0],back[1]<=.75*back[0],new[1]<=1.25*new[2]+.01,all(old[:,1]<=1.2*old[:,0]+.005)]
    assert r['checks']==checks and all(checks)==r['passes'] and r['viable']==(max(new[2],tail[:8,0,2].mean())<.30) and r['recall']==(recall[1]<=.8*recall[2])
    results.append([r['entry'],stop,v[-1,1,3],*new,*back,*recall,*old.ravel(),tail[:8,0,2].mean(),*tail[:8,:,1].mean(0),*np.array(r['first'])[10:18,:,0].mean(0)])
for k in ('passes','viable','recall','checks'):print(k,np.sum([r[k] for r in R],0))
for r in R:
    if not r['passes'] or not r['recall']:print(r['seed'],r['checks'],r['recall'])
z=np.array(results)
for subset in [z,z[z[:,0]==28],z[z[:,0]<28]]:print(len(subset),subset.mean(0).round(5))
print(z.std(0).round(5))
