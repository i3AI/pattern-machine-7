from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
 for off,n in [(0,36),(6,72)]:
    x,g,s,c,state,m,p=source(k,n)
    d=dict(np.load(here/f'raw{k}_{n}.npz'))
    b=d['base'][::8];y=x.reshape(-1,8,n);obs=m.reshape(-1,8,n)
    actual=y.mean(1)
    v=obs.any(1)
    residual=((y*obs).sum(1)/obs.sum(1).clip(1)-b)*v
    cmd=d['signs'].repeat(32,0)*c[np.arange(len(c))[:,None],d['groups'].repeat(32,0)]
    z=residual*cmd
    assert np.array_equal(cmd,d['action'])
    if not k:
        q=x.copy();q[~m]=82;q[1024*8:]=22
        u=slow(q,m,b,c,d)
        assert np.allclose(u['future'][:1025],d['future'][:1025])
    for t in [512,1280,1504]:
        h=slice(t-256,t)
        for i in [0,n-1]:
            for L,w in enumerate([1,4,16]):
                peers=[]
                for u in range(t-w,t):
                    ids=(d['groups'][u//32]==d['groups'][u//32,i])&v[u]
                    peers.append(z[u,ids].sum()/max(1,ids.sum()))
                assert np.isclose(np.mean(peers),d['feat'][0,t,i,L])
            assert np.allclose(d['future'][t,3,i],np.clip(b[t,i]+d['feat'][0,t,i,1]*cmd[t,i],0,1))
            for j in [0,1,2,5]:
                a=d['feat'][j,:,i] if j<3 else c
                ok=v[h,i];u=a[h][ok];lab=(z if j<3 else residual)[h,i][ok]
                q=u-u.mean(0)
                w=np.linalg.lstsq(np.vstack([q,np.eye(q.shape[1])*np.sqrt(.01*len(q))]),np.r_[lab-lab.mean(),np.zeros(q.shape[1])],rcond=None)[0]
                pred=b[t,i]+(lab.mean()+(a[t]-u.mean(0))@w)*(cmd[t,i] if j<3 else 1)
                assert np.isclose(np.clip(pred,0,1),d['future'][t,j,i])
    for j in range(6):
        lo,hi=periods[j//3];cols=np.where((p[j//3]//12)%3==j%3)[0]
        pr=d['future'][lo:hi][:,:,cols]
        assert np.allclose(r['cost'][off+j],((pr-actual[lo:hi,None,cols])**2).mean((0,2)))
        err=(d['pred'][lo:hi,:,1]-y[lo:hi,1:].mean(1)[:,None])**2
        assert np.allclose(r['rates'][off+j],err.transpose(0,2,1)[:,cols][~obs[lo:hi,0][:,cols]].mean(0))
        for a in r['data'][off+j]:
            assert np.allclose(a['truth'],actual[a['i'],cols]) and np.allclose(a['pred'],pr[a['i']-lo])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([888,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
r=np.array([x['rates'] for x in rows])
for i in [0,3,6,9]:
 b=v[:,i:i+3].mean(1);q=r[:,i:i+3].mean(1)
 print(i,b.mean(0).round(6),'response-direct savings',np.quantile((q[:,3]-q[:,0])[idx].mean(1),[.025,.975]))
 for j in [0,3]:
    print(j,np.quantile((b-b[:,j:j+1])[idx].mean(1),[.025,.975],0).round(6),'failed flat',np.where(b[:,j]>=b[:,5])[0], 'harm',np.where(np.quantile((v[:,i:i+3,5]-v[:,i:i+3,j])[idx].mean(1),.975,0)<0)[0])
