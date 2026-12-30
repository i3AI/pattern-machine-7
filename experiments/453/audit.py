from run import *
R=json.loads((here/'results.json').read_text());eligible=[]
for row in R:
    d=row['domain'];ix=order(d,row['shuffle'])
    for i,j in zip(edges,edges[1:]):assert np.array_equal(np.sort(ix[i:j]),np.arange(i,j))
    y=data(d)[ix]
    f=features(y);z=encode(f)
    truth=np.einsum('bti,btj->bij',y[:,:60],y[:,4:])/60
    truth=truth.reshape(-1,64)
    if not row['shuffle']:
        f2={k:v.copy() for k,v in f.items()}
        for v in f2.values():v[2048:]=0
        for k,v in encode(f2).items():assert np.allclose(v[:2048],z[k][:2048])
    for h,lead in enumerate((1,4)):
        train=np.arange(2048,4096-lead);avg=truth[train+lead].mean(0)
        source={**dict(Constant=np.tile(avg,(7168,1)),Persist=truth),**z}
        for m,(name,v) in enumerate(source.items()):
            assert name==row['names'][m]
            if m<2:pred=v
            else:
                x=(v-v[train].mean(0))/v[train].std(0).clip(1e-6)
                u=x[train]
                weight=np.linalg.solve(u.T@u/len(u)+.01*np.eye(u.shape[1]),u.T@(truth[train+lead]-avg)/len(u))
                pred=avg+x@weight
            for k,i in enumerate(edges[2:-1]):
                ids=np.arange(i,i+384-lead);e=row['examples'][h*8+k]
                assert e['i']==i and np.allclose(e['block'],y[i]) and np.allclose(e['codes'][m],v[i])
                assert np.allclose(e['target'],truth[i+lead]) and np.allclose(e['out'][m],pred[i])
                assert np.isclose(np.mean((pred[ids]-truth[ids+lead])**2),row['loss'][h][k][m])
for a,b in ((R[0],R[1]),(R[2],R[3])):
    v,c=[np.array(x['loss']) for x in (a,b)]
    r=v.mean(1)/v.mean(1)[:,0,None];q=c.mean(1)/c.mean(1)[:,0,None]
    count=(v/v[:,:,:1]<=.95).sum(1)
    good=(count>=6)&(r<=.95)&(q>.95)
    assert np.array_equal(good,a['good']) and np.array_equal(count,a['count']) and np.allclose(r,a['rel']) and np.allclose(q,a['control'])
    assert a['opportunity']==good.all(0).any() and [a[k] for k in ('mean','slopes','joint')]==good.all(0)[[2,3,5]].tolist()
    best=r[:,good.all(0)].min(1) if good.all(0).any() else None
    print(a['domain'],'mean error',v.mean(1)[:,0],'best qualifying',best)
    for j,k in enumerate(a['names']):print(k,r[:,j].round(4),count[:,j],q[:,j].round(4))
    eligible.append((good&(r<=1.05*r[:,10,None])&(r<=.95*r[:,2,None])&(r<=.95*r[:,8,None])).all(0))
print('joint criteria',np.flatnonzero(np.all(eligible,0)))
