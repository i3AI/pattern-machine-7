from run import *
rows=json.loads((here/'results.json').read_text());scores=np.load(here/'scores.npy')
for k,row in enumerate(rows):
    actions=np.load(here/f'practice{k}.npy')
    assert np.array_equal(actions,np.load(here.parent/'736'/f'actions{k}.npy'))
    _,u,m,*_=world(k);idx,rot,b,state,_,(x0,g0),_=setup(k)
    alpha,_,(x1,g1),_=generate(k)
    raw=np.vstack([x0,x1])[np.arange(len(actions)),actions]
    for t,act in enumerate(raw):
        if t<len(idx):
            i=(idx[t]+k)%2
            state=move(state,feat(act,u[i])@m@rot[i],b)
        else:
            h=alpha[t-len(idx)]
            state=sum(q*move(state,feat(act,u[j])@m@rot[j],b) for j,q in enumerate([h,1-h]))
    state=np.tile(state,(6,1))
    x,g,gg,coin,rand,noise=more(k)
    picks=np.load(here/f'acts{k}.npy')
    ts=np.arange(len(x));mask=coin&(ts%4!=0)
    assert (picks[mask][:,[0,1,2,3,5]]==rand[mask,None]).all()
    n=len(actions)-39
    assert row['counts']==[n+int((ts[:-39]%4!=0).sum())]*2+[n+int(mask[:-39].sum()),n,n,n+int((ts[:-39]%4!=0).sum())]
    _,a,B,d=kernels(k)
    pulses=effect(x,u)@a
    past=np.broadcast_to((effect(raw,u)@a)[:,None],(len(raw),6,3))
    feed=np.concatenate([past,pulses[ts[:,None],picks]])
    realized=np.zeros((3072,6,6));values=np.zeros((3072,8))
    for j,rho in enumerate([.7,.82,.9]):
        f=np.zeros(6)
        for t in range(len(feed)):
            f*=rho
            if t>=d[j]:f+=feed[t-d[j],:,j]
            if t>=len(raw):realized[t-len(raw)]+=f[:,None]*B[:,j]
        for lag in range(d[j],40):
            values+=pulses[:,:,j]*(gg[lag:lag+3072]@B[:,j])[:,None]*rho**(lag-d[j])/40
    assert np.allclose(-np.einsum('tmi,ti->tm',realized,gg[:3072]),scores[k,:,1])
    assert np.allclose(values.max(1)[:,None]-values[ts[:,None],picks],scores[k,:,0])
    motor=[feat(x,u[i])@m@rot[i] for i in range(2)]
    for t in ts:
        h=alpha[t%128]
        y=h*move(state[:,None],motor[0][t],b)+(1-h)*move(state[:,None],motor[1][t],b)
        val=y@g[t]
        assert np.allclose(val.max(1)-val[np.arange(6),picks[t]],scores[k,t,2])
        state=y[np.arange(6),picks[t]]
    for e in row['data']:
        j=e['t']
        assert np.allclose(e['target'],values[j]-values[j].mean()) and np.allclose(e['gauge'],realized[j])
        pred=np.array(e['p']);im=(np.array(e['body'])@g[j]).argmax(1)
        expect=pred.argmax(1) if j%4 else im.copy()
        if j%4 and coin[j]:expect[:]=rand[j]
        expect[4]=im[4]
        assert np.array_equal(expect,picks[j])
    cost=[]
    for v in np.split(scores[k],2):cost.extend([v[ts[:1536]%4!=0,0].mean(0),v[:,1].mean(0),v[::4,2].mean(0)])
    cost.extend(np.load(here/f'test{k}.npy').mean(1))
    assert np.allclose(cost,row['cost'])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([737,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0).round(6))
for i in [3,4,5,6]:
    print(i,a[i,:,1:3].round(5),[np.flatnonzero(d[:,i,j]<=0).tolist() for j in [1,2,3,4]])
