from run import *
rows=json.loads((here/'results.json').read_text());scores=np.load(here/'scores.npy')
for k,row in enumerate(rows):
    _,u,m,*_=world(k)
    idx,rot,b,state,st0,(x0,g0),_=setup(k)
    prioracts=np.load(here/f'prior{k}.npy')
    assert np.array_equal(np.load(here.parent/'734'/f'acts{k}.npy')[:,0,0],prioracts)
    for t,c in enumerate((idx+k)%2):state=move(state,feat(x0[t,prioracts[t]],u[c])@m@rot[c],b)
    state=np.tile(state,(6,1))
    alpha,st,(x,g),(xx,gg)=generate(k)
    acts=np.load(here/f'acts{k}.npy')
    weights=np.array(row['weights'])
    assert np.allclose(weights[:,:4].sum(2),1) and weights.min()>-1e-10
    assert np.allclose(weights[0],weights[0,:1],atol=1e-10)==False
    examples={e['t']:e for pair in row['data'] for e in pair}
    if k==0:
        net,_,_,_,_,_,_,base,_,_=prior(k)
        G=base.g.copy();fits=base.bank.f;ps,_=codes(net,x)
    for t,h in enumerate(alpha):
        def target(s,a):
            impulse=sum(q*.5*np.tanh(feat(a,u[c])@m@rot[c]@b) for c,q in enumerate([h,1-h]))
            p=s[...,:3];vel=s[...,3:]
            for l in range(4):
                vel=.84*vel-.18*p+(impulse if l==0 else 0)
                p=p+vel
            return np.concatenate([p,vel],-1)
        y=target(state[:,None],x[t]);yy=target(st[t],xx[t])
        v=y@g[t];q=yy@gg[t];pick,test=acts[t]
        assert np.allclose(v.max(1)-v[np.arange(6),pick],scores[k,t,0])
        assert np.allclose(q.max()-q[test],scores[k,t,1])
        if t in examples:
            e=examples[t]
            assert np.allclose(e['state'],state) and np.allclose(e['y'],y)
            assert np.array_equal((np.array(e['p'])@g[t]).argmax(1),pick)
            assert np.allclose(weights[t,0]@np.array(e['parts']).reshape(len(weights[t,0]),-1),np.array(e['p'][0]).ravel())
            assert np.allclose(((np.array(e['probe']['p'])-yy)**2).mean((1,2)),scores[k,t,2])
        if k==0:
            w=weights[t,0];z=(G+.01*np.eye(len(w)))@w
            assert z.min()>=z@w-1e-7
            f=[bias(np.column_stack([a[t],np.tile(state[0],(8,1))])) for a in ps]
            p=np.stack([v.predict(a) for v,a in zip(fits,f)])
            assert np.argmax(w@(p@g[t]))==pick[0]
            j=pick[0];e=p[:,j]-y[0,j];G=.85*G+e@e.T
            for v,a in zip(fits,f):v.add(a[j:j+1],y[0,j:j+1])
        state=y[np.arange(6),pick]
    mask=abs(alpha-.5)<=.2
    assert np.allclose(row['cost'],np.vstack([scores[k].mean(0),scores[k,mask].mean(0),scores[k,~mask].mean(0)]))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([735,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0).round(6))
for i in (0,1,3,6):
    print(i,a[i,:,1:3].round(5),[np.flatnonzero(d[:,i,j]<=0).tolist() for j in (1,2,3,4)])
