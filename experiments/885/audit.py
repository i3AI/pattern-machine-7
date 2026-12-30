from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    for off,n in [(0,36),(18,72)]:
        err,m,p,net=source(k,n)
        d=dict(np.load(here/f'raw{k}_{n}.npz'));pred=d['pred'];h=d['h']
        if k==0:
            u=np.where(m,err,777.);u[4096:]=8
            a,b=risk(u,m,net)
            assert np.allclose(a[:513],pred[:513])
        for i in [512,800,1280]:
            for span,col in [(128,1),(8,0)]:
                s=slice(i*8-span,i*8)
                v=m[s].sum(0)
                assert np.allclose(((err[s]*m[s]).sum(0)/np.maximum(1,v))[v>0],h[i,v>0,col])
            for site in [0,n-1]:
                ix=np.arange(i-128,i+1)
                q=net[ix//32,0,site,:4]
                x=np.c_[h[ix,site],h[ix[:,None],q].reshape(129,8)]
                sl=slice(8*(i-128),8*i)
                count=m[sl,site].reshape(-1,8).sum(1)
                y=(err[sl,site]*m[sl,site]).reshape(-1,8).sum(1)/np.maximum(count,1)
                b=x[:-1][count>0];y=y[count>0]
                w=np.linalg.lstsq(np.vstack([b-b.mean(0),np.sqrt(len(b)*.01)*np.eye(10)]),np.r_[y-y.mean(),np.zeros(10)],rcond=None)[0]
                assert np.allclose(np.clip(y.mean()+(x[-1]-b.mean(0))@w,0,1),pred[i,0,site])
        for j in range(18):
            lo,hi=periods[j//6];ids=np.where(p[int(lo>=6144)]//12%3==j%6//2)[0]
            a=pred[lo//8:hi//8][:,:,ids]
            y=err[lo:hi,ids].reshape(-1,8,len(ids)).mean(1)
            f=decisions(a)
            assert np.allclose(f.sum(2),len(ids)//4)
            assert np.allclose((f*a).sum(2),np.sort(a,axis=2)[:,:,-(len(ids)//4):].sum(2))
            e=(((a-y[:,None])**2) if j%2 else ((1-f)*y[:,None])).mean(2)
            assert np.allclose(r['cost'][off+j],e.mean(0))
            for case,i in zip(r['data'][off+j],[0,e[:,0].argmax()]):
                assert np.allclose(case['truth'],y[i]) and np.allclose(case['pick'],f[i]) and np.allclose(case['pred'],a[i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([885,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
for i in range(0,36,2):
 print(i,v[:,i].mean(0).round(5),a[i,1:,1].round(5),np.quantile((v[:,i,6,None]-v[:,i,[1,4]])[idx].mean(1),.025,0).round(5),np.where(d[:,i,1]<=0)[0])
print('upper calibration',a[1::2,1,2].round(6))
