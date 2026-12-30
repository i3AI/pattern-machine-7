from run import *
rows=json.loads((here/'results.json').read_text())
def ls(a,y,v,b):
    x=a[v];z=y[v];u=x-x.mean(0)
    w=np.linalg.lstsq(np.vstack([u,np.eye(u.shape[1])*np.sqrt(.01*len(x))]),np.r_[z-z.mean(),np.zeros(u.shape[1])],rcond=None)[0]
    return np.clip((b-x.mean(0))@w+z.mean(),-.5,.5)
for k,r in enumerate(rows):
    for off,n in [(0,36),(18,72)]:
        x,m,p=sample(k,n);d=dict(np.load(here/f'raw{k}_{n}.npz'))
        links=d['links']
        assert np.all(np.diff(np.sort(links,3),axis=3)>0) and not np.any(links==np.arange(n)[None,None,:,None])
        assert np.array_equal(links[16,0],links[16,4]) and np.all(links[16:,4]==links[16,0])
        if k==0:
            z=np.where(m,x,-333.);z[512,0]=76;z[513:]=40
            alt=runnet(z[:768],m[:768],[881,n,k])
            assert np.array_equal(alt['pred'][:512],d['pred'][:512])
            assert np.array_equal(alt['pred'][512,:,:,0],d['pred'][512,:,:,0])
        h=np.zeros_like(x);a=np.zeros(n)
        for i in range(len(x)-1):
            a=np.where(m[i],.9*a+.1*(x[i]-.5),a)
            h[i+1]=np.where(m[i],x[i]-.5,a)
        z=np.where(m,x-.5,0)
        for t in [4096,6144,10496]:
            for c in [0,n-1]:
                for j in range(7):
                    ids=links[t//256,j if j<4 else 4,c] if j not in [4,5] else ([] if j==4 else np.delete(np.arange(n),c))
                    for l in [0,1]:
                        ix=slice(t-512,t+1)
                        b=np.c_[h[ix,c],h[ix][:,ids]]
                        if l:b=np.c_[b,z[ix][:,ids]]
                        guess=ls(b[:-1],z[t-512:t,c],m[t-512:t,c],b[-1])
                        assert abs(guess+.5-d['pred'][t,j,l,c])<2e-6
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
idx=np.random.default_rng([881,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
print('same lane',np.mean([r['rates'] for r in rows],0).round(3))
for i in range(36):
 if i%2 and i%18<12:continue
 q=np.quantile((v[:,i,2:]-v[:,i,1,None])[idx].mean(1),.025,0)
 print(i,v[:,i].mean(0).round(5),a[i,1:,1].round(5),q.round(5))
 if i%18>=12:print('lost to local',np.where(d[:,i,4]<=0)[0])
