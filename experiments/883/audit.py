from run import *
rows=json.loads((here/'results.json').read_text())
def ls(a,y,v,b):
    x=a[v];z=y[v];u=x-x.mean(0)
    w=np.linalg.lstsq(np.vstack([u,np.eye(u.shape[1])*np.sqrt(.01*len(x))]),np.r_[z-z.mean(),np.zeros(u.shape[1])],rcond=None)[0]
    return np.clip((b-x.mean(0))@w+z.mean(),-.5,.5)
for k,r in enumerate(rows):
    for off,n in [(0,36),(18,72)]:
        x,m,p,old=source(k,n);d=dict(np.load(here/f'raw{k}_{n}.npz'))
        links=d['contacts'];pick=d['picks']
        assert np.all(np.diff(np.sort(links,3),axis=3)>0) and not np.any(links==np.arange(n)[None,None,:,None])
        assert np.array_equal(np.take_along_axis(links[:-1],pick[:-1],3),links[1:,:,:,:4])
        assert np.all(links[16:,1,:,:4]==links[16,0,:,:4])
        if k==0:
            q=np.where(m,x,700.);q[512,0]=50;q[513:]=22
            u=live(q[:768],m[:768],[883,k,n])
            assert np.array_equal(u['pred'][:512],d['pred'][:512]) and np.array_equal(u['pred'][512,:,:,0],d['pred'][512,:,:,0])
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
        d['pred']=np.concatenate([d['pred'],old],1)
        for j in range(18):
            lo,hi=periods[j//6];l=1-j%2
            route=p[int(lo>=6144)]
            cols=np.where((route//12)%3==j%6//2)[0]
            v=d['pred'][lo:hi,:,l][:,:,cols]
            y=x[lo:hi,cols];mask=~m[lo:hi,cols] if l else np.ones_like(y,bool)
            e=((v-y[:,None])**2)*mask[:,None]
            assert np.allclose(r['cost'][off+j],e.sum((0,2))/mask.sum())
            for a in r['data'][off+j]:
                t=a['i']-lo
                assert np.allclose(a['truth'],y[t]) and np.allclose(a['pred'],v[t])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([883,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
print('same lane',np.mean([r['rates'] for r in rows],0).round(3))
for i in range(36):
 if i%2 and i%18<12:continue
 print(i,v[:,i].mean(0).round(5),a[i,1:,1].round(5),np.where(d[:,i,5]<=0)[0])
