from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x=sample865(k);d=dict(np.load(here/f'raw{k}.npz'))
    if k==0:
        z=x.copy();z[70:,3:]=42;z[71:]=32
        alt=stream(z[:96])
        assert np.allclose(alt['S'][:71],d['S'][:71]) and np.allclose(alt['P'][70,:,:4],d['P'][70,:,:4])
    for key in ['W','U']:
        assert np.linalg.matrix_rank(d[key][:,:,:-1],tol=1e-8).max()<=4
        assert np.allclose(d[key][48:,[3,9]],d[key][48,[3,9]])
    for j in range(12):
        b=d['P'][:,j].mean(1) if j%6 not in [1,5] else x.mean(1)
        q=np.vstack([np.full((2,12),.5),b])
        s=np.c_[q[:-2],q[1:-1],np.ones(len(x))]
        f=np.vstack([np.full((2,12),.5),x.reshape(-1,12)])
        c=d['S'][:,j] if j%6!=2 else np.zeros_like(b)
        if j%6==5:c=q[1:-1]
        t=np.c_[f[:-2],f[1:-1],c.repeat(8,0),np.ones(len(f)-2)]
        for key,features,truth,obs in [('U',s,x.mean(1),d['S'][:,j]),('W',t,x.reshape(-1,12),d['P'][:,j])]:
            w=d[key][:,j];z=features.reshape(96,-1,len(w[0]))
            assert np.allclose(np.clip(z@w,0,1),obs.reshape(96,-1,12))
            if k==0:
                h=50 if j%6!=3 else 48;n=z.shape[1]*h
                wt=np.repeat((0. if j%6==4 else 1. if j<6 else .75)**np.arange(h-1,-1,-1),z.shape[1])
                a=features[:n,:-1];y=truth[:n]
                ma=np.average(a,0,wt);my=np.average(y,0,wt)
                a=(a-ma)*np.sqrt(wt[:,None]);y=(y-my)*np.sqrt(wt[:,None])
                u=np.linalg.solve(a.T@a+.01*wt.sum()*np.eye(a.shape[1]),a.T@y)
                v=np.linalg.svd(a@u,False)[2][:4]
                assert np.allclose(u@v.T@v,w[50,:-1],atol=1e-7)
    for i,pair in enumerate(r['data']):
        ids=list(range(i//18*6,i//18*6+6))+[12]
        h=[1536,1920,384][i%18//6]+512*(i%6//2)
        y=(x if i%2==0 else x.mean(1))[h:h+128].reshape(128,-1)
        pred=d['PS'[i%2]][h:h+128,ids].reshape(128,7,-1)
        e=((pred-y[:,None])**2).mean(2)
        assert np.allclose(e.mean(0),r['cost'][i])
        for a,l in zip(pair,[0,e[:,0].argmax()]):
            assert np.allclose(a['pred'],pred[l]) and np.allclose(a['truth'],y[l]) and np.allclose(a['history'],x[h+l-1,-2:])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([865,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
for i in list(range(12))+list(range(18,30)):
 print(i,v[:,i].mean(0).round(5),a[i,:,1].round(5),np.where(d[:,i,2 if i%2==0 else 1]<=0)[0])
print('prior late',v.mean(0)[[12,13,14,15,16,17,30,31,32,33,34,35],0])
