from run import *
from pm7.integrated.r738.unit import fit
rows=json.loads((here/'results.json').read_text());scores=np.load(here/'scores.npy')
for k,row in enumerate(rows):
    other,g,x,coin,opt,noise=stream(k)
    _,u,*_=world(k);_,a,B,d=kernels(k);rho=np.array([.7,.82,.9])
    log=np.load(here/f'log{k}.npy');tests=np.load(here/f'test{k}.npy')
    idx=np.arange(6144);change=(idx>=1536)&(idx<4608)
    assert np.array_equal(log[:,1,4],change)
    assert (log[coin,0]==opt[coin,None]).all() and (log[:,0,5]==opt).all()
    pulse=effect(x,u)@a;pulse[change]=effect(x[change],u)@other
    val=np.zeros((6144,8))
    for j in range(3):
        for lag in range(d[j],40):
            val+=pulse[:,:,j]*(g[lag:lag+6144]@B[:,j])[:,None]*rho[j]**(lag-d[j])/40
    val-=val.mean(1,keepdims=True)
    assert np.allclose(val.max(1)[:,None]-val[idx[:,None],log[:,0]],scores[k])
    r=np.random.default_rng([738,k,1])
    for j,end in enumerate([1536,4608,6144]):
        assert np.allclose(row['usage'][j],log[end-768:end,1].mean(0))
        assert np.allclose(row['cost'][2*j:2*j+2],[scores[k,end-768:end].mean(0),tests[j].mean(0)])
        for e in row['data'][j]:
            t=e['t'];assert np.allclose(e['y'],val[t]) and np.array_equal(log[t,0],e['pick'])
            if not coin[t]:assert np.array_equal(np.array(e['p'])[:-1].argmax(1),log[t,0,:5])
        xx=r.normal(size=(512,8,12));c=r.integers(4,40,size=512);w=r.uniform(2,8,512)
        G=r.normal(size=(512,6));G/=np.linalg.norm(G,axis=1,keepdims=True)
        T=np.exp(-.5*((np.arange(40)-c[:,None])/w[:,None])**2);T/=T.sum(1,keepdims=True)
        z=effect(xx,u)@(other if j==1 else a);q=np.zeros_like(z);value=np.zeros((512,8))
        for l in range(40):
            q=q*rho+z*(d==l)
            value+=T[:,l,None]*np.einsum('nij,nj->ni',q@B.T,G)
        assert np.allclose(abs((value.max(1)[:,None]-value)[:,None,:]-tests[j,:,:,None]).min(2),0)
    if k:continue
    net,u,old,p,y,actions,ag,state,s,inputs,*_=history(k)
    base=Trace(k)
    for z in zip(old,p,y):base.update(*z)
    prior=fit(base.pub);tmp=None;P=np.concatenate(codes(net,x)[0],-1)
    feed=np.vstack([inputs[-40:],pulse[idx,log[:,0,0]]])
    ys=[];diff=[];issued={};pairs=[]
    for t in idx:
        if t%32==0 and len(pairs)>=48:
            xx,yy=map(np.stack,zip(*pairs[-384:]))
            xx-=xx.mean(0);yy-=yy.mean(0)
            ww=np.linalg.solve(xx.T@xx+np.eye(18),xx.T@yy)
            q=np.linalg.qr(ww@np.linalg.svd(xx@ww,full_matrices=False)[2][:3].T)[0]
            tmp=q@np.linalg.solve(q.T@xx.T@xx@q+np.eye(3),q.T@xx.T@yy)
        assert log[t,1,0]==(sum(diff[-96:])>0)
        if tmp is not None and coin[t]:
            f=P[t,log[t,0,0]]-P[t].mean(0)
            issued[t]=(f@prior,f@tmp)
        s=s*rho+feed[t+40-d,np.arange(3)]
        ys.append(s@B.T+noise[t])
        if t>=39 and coin[t-39]:
            ans=np.concatenate(ys[-40:]);pairs.append((P[t-39,log[t-39,0,0]],ans))
            if t-39 in issued:
                o,n=issued[t-39];diff.append(((ans-o)**2-(ans-n)**2).sum())
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([738,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0).round(5));print(np.array([r['usage'] for r in rows])[:,:,0].mean(0))
for i in [0,2,4]:print(i,a[i,:,1:3].round(5),[np.flatnonzero(d[:,i,j]<=0).tolist() for j in [1,2,3,4]])
