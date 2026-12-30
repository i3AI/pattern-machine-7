from run import *
rows=json.loads((here/'results.json').read_text())
def ls(a,y,v,b):
    x=a[v];z=y[v];u=x-x.mean(0)
    w=np.linalg.lstsq(np.vstack([u,np.eye(u.shape[1])*np.sqrt(.01*len(x))]),np.r_[z-z.mean(),np.zeros(u.shape[1])],rcond=None)[0]
    return np.clip((b-x.mean(0))@w+z.mean(),-.5,.5)
for k,r in enumerate(rows):
    for off,n in [(0,36),(36,72)]:
        x,_,p=sample(k,n);d=dict(np.load(here/f'raw{k}_{n}.npz'))
        links=d['contacts'];pick=d['picks'];mask=d['mask'];h=n//4
        order=schedule(k,n,len(x));audit=np.argsort(order,1)<h
        assert np.all(mask.sum(2)==n//2) and not np.any(mask&audit[:,None])
        assert np.all(np.diff(np.sort(links,3),axis=3)>0) and not np.any(links==np.arange(n)[None,None,:,None])
        assert np.array_equal(np.take_along_axis(links[:-1],pick[:-1],3),links[1:,:,:,:4])
        assert np.array_equal(mask[:,2],(order.argsort(1)>=h)&(order.argsort(1)<3*h))
        for t in range(0,len(x),256):
            if t<1024 or t%6144>=5120:
                assert np.all(mask[t:t+256]==mask[t:t+256,2:3]);continue
            for j in [0,1]:
                def risk(end):
                    sl=slice(end-256,end)
                    ids=order[sl].argsort(1);c=(ids>=h)&(ids<2*h)
                    assert np.all(mask[sl,j][c])
                    return (((d['pred'][sl,j,0]-x[sl])**2)*c).sum(0)/c.sum(0)
                y=risk(t) if not j else risk(t-256)-risk(t)
                opt=order[t:t+256,2*h:]
                chosen=np.take_along_axis(opt,np.argsort(-y[opt],1,kind='stable')[:,:h],1)
                assert np.all(np.take_along_axis(mask[t:t+256,j],chosen,1))
        if not k:
            q=np.where(audit,700.,x);q[1537:]=444.
            u=live(q[:1792],order[:1792],[886,k,n,1])
            assert np.array_equal(u['pred'][:1537],d['pred'][:1537])
            assert np.array_equal(u['pred'][1537,:,0],d['pred'][1537,:,0])
        m=mask[:,0]
        z=np.where(m,x-.5,0)
        for c in [0,n-1]:
            ema=np.zeros(n);last=ema.copy()
            for t in range(len(x)):
                j=t//256
                if t%256==0:
                    peers=links[j,0,c]
                    ema[peers[4:]]=0;last[peers[4:]]=0
                    if not j:
                        q=np.zeros((len(x),n));v=np.zeros_like(q)
                    if j in [16,24,41]:
                        ids=links[j,0,c,:4];h=slice(t-512,t+1)
                        q[t]=last;v[t]=z[t]
                        a=np.c_[q[h,c],q[h][:,ids],v[h][:,ids]]
                        for l,dims in enumerate([5,9]):
                            guess=ls(a[:-1,:dims],z[t-512:t,c],m[t-512:t,c],a[-1,:dims])
                            assert np.isclose(guess+.5,d['pred'][t,0,l,c],atol=2e-6)
                    q[max(0,t-256):t,peers[4:]]=0;v[max(0,t-256):t,peers[4:]]=0
                if j in [14,15,22,23,39,40]:
                    q[t]=last;v[t]=z[t]
                    if j in [15,23,40] and t%256==255:
                        scores=[]
                        for i,sender in enumerate(peers):
                            ids=np.arange(t+1-(512 if i<4 else 256),t+1)
                            h=ids[m[ids,c]&m[ids,sender]]
                            a=x[h,c]-x[h,c].mean();b=x[h,sender]-x[h,sender].mean()
                            scores.append(abs(a@b)/np.sqrt((a@a)*(b@b)+1e-12))
                        assert np.allclose(np.sort(scores)[-4:],np.array(scores)[pick[j,0,c]])
                ema+=.1*(z[t]-m[t]*ema)
                last=np.where(m[t],z[t],ema)
        for j in range(36):
            lo,hi=periods[j//6];l=1-j%2
            route=p[int(lo>=6144)]
            cols=np.where((route//12)%3==j%6//2)[0]
            v=d['pred'][lo:hi,:,l][:,:,cols]
            y=x[lo:hi,cols];sc=audit[lo:hi,cols]
            e=((v-y[:,None])**2)*sc[:,None]
            assert np.allclose(r['cost'][off+j],e.sum((0,2))/sc.sum())
            assert np.allclose(r['rates'][(off+j)//2],mask[lo:hi][:,:,cols].mean((0,2)))
            for a in r['data'][off+j]:
                t=a['i']-lo
                assert np.allclose(a['truth'],y[t]) and np.allclose(a['pred'],v[t]) and np.array_equal(a['sel'],sc[t])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([886,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
print(np.mean([r['rates'] for r in rows],0)[[0,1,2,27,28,29]].round(3))
for i in [0,6,12,18,24,30,36,42,48,54,60,66]:
 z=v[:,i:i+6].reshape(12,3,2,3)
 diff=z[:,:,:,2:]-z[:,:,:,:2]
 b=diff.mean(1)[:,0]
 print(i,z[:,:,0].mean((0,1)).round(6),np.quantile(b[idx].mean(1),[.025,.975],0).round(6).ravel(),(b>0).sum(0))
 if i%18==12:
    print('harm',np.argwhere(np.quantile(diff[idx].mean(1),.975,0)<0),'failed',[np.where(col<=0)[0] for col in b.T])

