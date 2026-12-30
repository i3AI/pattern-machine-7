from run import *
def basis(x):
    v=np.linalg.svd(x,full_matrices=False)[2][:8].T
    return np.column_stack([col if col[np.argmax(abs(col))]>0 else -col for col in v.T])

def solve(a,b):
    x=a-a.mean(0)
    w=np.linalg.lstsq(np.vstack([x,np.eye(a.shape[1])]),np.vstack([b-b.mean(0),np.zeros((a.shape[1],b.shape[1]))]),rcond=None)[0]
    return lambda h:(h-a.mean(0))@w+b.mean(0)

def project(s,hist,n,h):
    ids=np.arange(max(7,n-1028),n-4)
    assert ids[-1]+4==n-1 and len(ids)<=1024
    x=hist[ids];y=s[ids[:,None]+[1,2,4]].reshape(len(ids),24)
    fun=solve(x,y)
    return [(fun(h)-y.mean(0))@basis(fun(x)-y.mean(0)),(h-x.mean(0))@basis(x-x.mean(0)),fun(h)]

R=load(479);assert [q['seed'] for q in R]==list(range(43200,43220))
for r,v,z,ref,q in zip(*map(load,[463,465,470,478]),R):
    ch=prev.prev.prev.prev.prev.prefix(r,v,z)
    seed=q['seed'];s,old,bank,t,cut=data(ch,seed)
    assert np.allclose(bank,ref['banks'][0])
    for ex in ref['examples']:
        assert np.allclose(ex['state'][0],s[ex['i']]) and np.allclose(np.array(ex['pred'])[:2,0],old[ex['i']])
    split=1024+cut;assert q['split']==split
    train=np.concatenate([np.linspace(a+128,b-8,256,dtype=int) for a,b in [(0,1024),(1024,split)]])
    assert np.array_equal(train,q['calibration']) and max(train)+7<split
    test=np.r_[split:split+1017,split+1024:len(t)-7];ids=np.r_[train,test]
    hist=np.stack([np.roll(s,i,axis=0) for i in range(7,-1,-1)],1).reshape(-1,64)
    h=hist[ids]
    fixed=project(s,hist,split//64*64,h)
    live=[y.copy() for y in fixed]
    n=(test+1)//64*64
    for end in np.unique(n):
        mask=np.flatnonzero(n==end)+512
        assert min(ids[mask])>=end-1
        if end==split//64*64:continue
        for val,new in zip(live,project(s,hist,end,h[mask])):val[mask]=new
    rnd=np.linalg.qr(np.random.default_rng([seed,479]).normal(size=(64,8)))[0]
    features=[*live,*fixed,h@rnd,h.reshape(-1,8,8).mean(1),s[ids],old[ids,0],h,np.zeros((len(h),1))]
    def actual(y,indices):return np.stack([y[indices+3],np.mean(y[indices[:,None]+[5,6,7]],1)],1)
    y=actual(s,train).reshape(-1,16)
    pred=np.stack([solve(x[:512],y)(x[512:]).reshape(-1,2,8) for x in features]+[old[test]],2)
    ans=actual(t,test);sample=np.searchsorted(test,q['I'])
    assert np.array_equal(test[sample],q['I']) and np.allclose(q['hist'],hist[test[sample]].reshape(-1,8,8))
    assert np.allclose(pred[sample],q['pred'],atol=1e-6) and np.allclose(ans[sample],q['target'])
    for k,x in enumerate(features):assert np.allclose(x[512+sample],q['inputs'][k],atol=1e-6)
    error=np.square(pred-ans[:,:,None]).mean(3)
    m=np.stack([error[:1017].mean(0),error[1017:].mean(0)])
    assert np.allclose(m,q['means']) and np.allclose(np.stack([error[:64].mean(0),error[1017:1081].mean(0)]),q['early'])
    a=m.mean(1)
    for j,(k,w) in enumerate([(0,1),(3,4),(9,1)]):
        best=np.array([min(row[w],*row[6:9]) for row in a])
        checks=[*(a[:,k]/a[:,11]<=.95),*(a[:,k]<=1.05*a[:,10]+.005),min(a[:,k]/best)<=.95,*(a[:,k]<=1.05*best+.005)]
        assert checks==q['checks'][j] and all(checks)==q['passed'][j]
    for label,k in [('wide',2),('full',10)]:assert bool(max(a[:,k]/a[:,11])<=.95)==q[label]
for k in ['passed','full','wide']:print(k,np.sum([q[k] for q in R],0))
for k in ['means','early']:
    a=np.array([q[k] for q in R]);print(k,a.mean(0).round(4),a.mean(2).std(0,ddof=1).round(4))
print('failures',np.sum(~np.array([q['checks'] for q in R]),0))
