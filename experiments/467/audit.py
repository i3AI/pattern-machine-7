from run import *
R=prev.load(467)
assert [z['seed'] for z in R]==list(range(43200,43220))
for z,v,b in zip(R,prev.load(466),prev.load(464)):
    x,y,order,durations=setup(v);beta=np.array(z['beta'])
    assert np.allclose(beta,gain(b))
    assert np.array_equal(x,z['x']) and np.array_equal(y,z['y'])
    assert np.array_equal(order,z['order']) and np.array_equal(durations,z['durations'])
    p=np.array(z['pred']);alarms=np.array(z['alarms'])
    starts=np.cumsum(durations)[:-1];assert np.array_equal(np.where(alarms[:,4])[0],starts)
    assert not alarms[:,3].any()
    for j in range(5):
        bank=np.stack([np.zeros((8,8)),*v['saved']])
        if j==2:
            perm=np.roll(np.eye(8),3,axis=1)
            bank=perm@bank@perm.T
        anchor=None;start=0;w=np.zeros((8,8));mat=.2*np.eye(8)
        for i in range(len(y)):
            assert np.max(abs(p[i,j]-x[i]@w))<1e-8
            if j<3:
                score=np.sum((p[i,j]-y[i])**2)/(.04*(1+x[i]@np.linalg.solve(mat,x[i])))
                assert (score>32)==alarms[i,j]
            if alarms[i,j]:start=i;anchor=w
            u=x[max(start,i-31):i+1];t=y[max(start,i-31):i+1]
            penalty=.2;prior=0;k=-1;g=0
            if anchor is not None and i-start<8:
                penalty=2.
                if j!=1:
                    opts=anchor@bank
                    k=np.linalg.norm(u@opts-t,axis=(1,2)).argmin()
                    a=(u@opts[k]).ravel();c=t.ravel();l=np.linalg.norm(a);m=np.linalg.norm(c)
                    f=np.array([1,a@c/max(l*m,1e-12),(a-c)@(a-c)/(l*l+m*m),min(l,m)/max(l,m)])
                    g=np.clip(f@beta,0,1);prior=g*opts[k]
            if j==0 and i+1<len(y):
                assert k==z['trace'][i+1][0] and abs(g-z['trace'][i+1][1])<1e-8
            mat=u.T@u+penalty*np.eye(8);w=np.linalg.solve(mat,u.T@t+penalty*prior)
    loss=((p-y[:,None])**2).mean(2)
    for key,value in summaries(loss,alarms,order,durations).items():assert np.allclose(value,z[key])
    print(v['seed'],np.where(~np.array(z['tests']))[0],z['timely'][0],z['false'][0],np.round(np.array(z['means'])[3],3))
for k in ('tests','passes','viable','false','stable','timely'):print(k,np.sum([z[k] for z in R],0))
m=np.array([z['means'] for z in R]);print(m.mean(0).round(5),m.std(0).round(5))
a=np.concatenate([z['early'] for z in R]);order=np.concatenate([z['order'] for z in R])
for h in (order<3,order==3):
    print(h.sum(),(a[h,0]<a[h,1]-1e-9).sum(),(a[h,0]>a[h,1]+1e-9).sum())
