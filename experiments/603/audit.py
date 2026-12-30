from run import *
rows=json.load(open(here/'results.json'));s=json.load(open(here/'estimates.json'))[0]
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def model():return np.zeros((16,16))
def fit(m):
    u,d,v=np.linalg.svd(m[:8,:8]+np.eye(8))
    return (v.T/d)@u.T@m[:8,8:]
for k,r in enumerate(rows):
    z,tag,q=world(k)
    assert np.all(tag[:48]==np.arange(48)[:,None]//16) and np.all(tag[48:160]==np.arange(112)[:,None]%3)
    eq(tag[160:208],(np.arange(160,208)[:,None]+np.arange(8))%3)
    C=np.zeros((5,5));prev=np.zeros(8,int)
    bank=[model()];known=[model() for _ in range(3)];pool=model();recent=model()
    loss=[];values=[]
    for t,keys in enumerate(tag):
        f=z[12*t:12*t+13].transpose(1,0,2);X=f[:,:12];Y=f[:,1:]
        W=np.array(list(map(fit,bank)));n=len(W);assert n==r['counts'][t]
        U=C[prev,:n]/(1+C[prev].sum(1,keepdims=True))
        pred=C[prev,:n].argmax(1)
        err=np.stack([np.sum((X@w-Y)**2,-1) for w in W])
        check=err[:,:,:4].sum(-1).argmin(0)
        post=err.sum(-1).argmin(0)
        bad=err.sum(-1).min(0)>(Y*Y).sum((1,2))
        if bad.any() and n<5 and all((np.array(r['history'][:t])[:,3]==j).sum()>=8 for j in range(n)) if t else False:
            post[bad]=n;bank.append(model())
        eq([prev,pred,check,post],r['history'][t])
        forecasts=[]
        for h in (1,4,5):
            u=check if h==5 else pred
            mats=[W[u],W[prev],W[pred[(np.arange(8)+1)%8]],W[check if h==5 else prev],W[u],np.stack([fit(known[j]) for j in keys])]
            mats.extend(np.tile(m,(8,1,1)) for m in [fit(pool),fit(recent),np.eye(8)])
            M=np.stack(mats)
            forecasts.append(np.einsum('ij,mijk->mik',f[:,4 if h==5 else 0],np.linalg.matrix_power(M,4 if h==4 else 1)))
        p=np.array(forecasts);y=f[:,[1,4,5]].transpose(1,0,2)
        true=(q[t]@y[...,None])[...,0]
        act=(q[t][:,None]@p[...,None])[...,0].argmax(-1)
        reg=true.max(-1)[:,None]-true[np.arange(3)[:,None,None],np.arange(8),act]
        e=((p-y[:,None])**2).mean(-1);values.append(np.max(e[0,0]-e[0,5]))
        loss.append(np.array([e.mean(-1),reg.mean(-1)]).transpose(1,0,2))
        for ex in r['samples']:
            if ex['t']==t:
                j=ex['site']
                for name,v in dict(x=f[j,:5],prior=U[j],pred=p[:,:,j],target=y[:,j],tag=keys[j],truth=true[:,j],pick=act[:,:,j],ids=np.array(r['history'][t])[:,j],q=q[t,:,j]).items():eq(ex[name],v)
        if t:np.add.at(C,(prev,post),1)
        recent=model()
        for j,(x,y) in enumerate(zip(X,Y)):
            m=np.c_[x,y];g=m.T@m
            for b in (recent,pool,bank[post[j]],known[keys[j]]):b+=g
        prev=post
    eq(loss,r['loss'])
    for j,g in enumerate((np.where((np.arange(48)%16)>=12)[0],[48],range(128,160),range(160,208),range(208,256))):
        eq(np.mean(np.array(loss)[list(g)],0),r['cost'][j]);eq(max(values[i] for i in g),r['samples'][2*j+1]['val'])
    print(k,flush=True)
a=np.array([r['cost'] for r in rows]);eq(a.mean(0),s['cost'])
draw=np.random.default_rng([603,2]).integers(12,size=(50000,12))
for ix,c in enumerate((0,5,6)):
    for j in range(5):
        v=a[:,j]-a[:,j,...,c,None]
        lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5],axis=0)
        eq(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1),s['effects'][ix][j])
print('verified')
