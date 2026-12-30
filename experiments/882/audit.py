from run import *
rows=json.loads((here/'results.json').read_text())
def ls(a,y,v,b):
    x=a[v];z=y[v];u=x-x.mean(0)
    w=np.linalg.lstsq(np.vstack([u,np.eye(u.shape[1])*np.sqrt(.01*len(x))]),np.r_[z-z.mean(),np.zeros(u.shape[1])],rcond=None)[0]
    return np.clip((b-x.mean(0))@w+z.mean(),-.5,.5)
for k,r in enumerate(rows):
    for off,n in [(0,36),(18,72)]:
        x,m,p,links,old=source(k,n);d=dict(np.load(here/f'raw{k}_{n}.npz'))
        assert np.array_equal(d['pred'][512:,6],old[512:])
        if k==0:
            z=np.where(m,x,16.)
            z[700,0]=30;z[701:]=22
            alt=stream(z[:768],m[:768],links,old)
            assert np.allclose(alt['pred'][512:700],d['pred'][512:700])
            assert np.allclose(alt['pred'][700,:,0],d['pred'][700,:,0])
        h=np.zeros_like(x);a=np.zeros(n)
        for i in range(len(x)-1):
            a=np.where(m[i],.9*a+.1*(x[i]-.5),a)
            h[i+1]=np.where(m[i],x[i]-.5,a)
        z=np.where(m,x-.5,0)
        for t in [4352,6400,10752]:
            net=links[t//256,1]
            for c in [0,n-1]:
                ports=net[c];msg=[]
                for sender in ports:
                    peers=net[sender]
                    u=np.c_[h[:,sender],h[:,peers],z[:,peers]*(peers!=c)]
                    q=slice(t-512,t-256)
                    v=ls(u[q],z[q,sender],m[q,sender],u[t-256:t+1])
                    msg.append(np.where(m[t-256:t+1,sender],z[t-256:t+1,sender],v))
                b=np.array(msg).T
                assert np.allclose(b[-1]+.5,d['msg'][t,c])
                a=np.c_[h[t-256:t+1,c],h[t-256:t+1,ports],b]
                assert np.allclose(ls(a[:-1],z[t-256:t,c],m[t-256:t,c],a[-1])+.5,d['pred'][t,0,c])
        for j in range(18):
            lo,hi=periods[j//6];route=p[int(lo>=6144)]
            cols=np.where((route//12)%3==j%6//2)[0]
            v=d['pred'][lo:hi][:,:,cols];y=x[lo:hi,cols]
            mask=~m[lo:hi,cols]
            if j%2:
                for t in range(lo,hi,256):
                    mask[t-lo:t-lo+256]&=~m[t:t+256,links[t//256,1,cols]].any(2)
            assert r['counts'][off+j]==mask.sum()
            e=((v-y[:,None])**2)*mask[:,None]
            assert np.allclose(r['cost'][off+j],e.sum((0,2))/mask.sum())
            for a in r['data'][off+j]:
                t=a['i']-lo
                assert np.allclose(a['truth'],y[t]) and np.allclose(a['pred'],v[t])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([882,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
for i in range(36):
 if i%18 in range(6,12):continue
 print(i,v[:,i].mean(0).round(5),a[i,[1,2,3,5,6],1].round(5),round(a[i,4,2],5))
 if i%2==0:print('losses vs delay',np.where(d[:,i,2]<=0)[0])
print('min count',np.min([r['counts'] for r in rows]))
