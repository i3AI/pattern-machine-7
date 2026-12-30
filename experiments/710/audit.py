from run import *
from pm7.integrated.r710.unit import Gate
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
a=np.array(json.loads((here/'estimates.json').read_text()))
old=np.load(here.parent/'709/scores.npy')
assert s.shape==(12,3,2,256,2,7)
assert not s[:,:2,:,128:].any()
assert np.allclose(s[:,:2,:,:128,:,3],old[:,:,:,:,1:,7],rtol=0,atol=1e-12)
def verify(d):
    return int(len(d)>=32 and np.sum(d)>2*np.linalg.norm(d))
for k,row in enumerate(rows):
    Y=streams(k)
    null=np.random.default_rng([710,k,9]).normal(0,.3,(2,256,34,4,8))[1]
    for i,n in enumerate([128,128,256]):
        assert np.allclose(np.array(row['cost'])[2*i:2*i+2],s[k,i,1,:n].mean(0))
        assert np.allclose(np.array(row['first'])[2*i:2*i+2],s[k,i,0,:n].mean(0))
        for t,(loc,ex) in enumerate(row['flags'][i]):
            q=1+np.cumprod(ex).sum()
            assert np.array_equal(s[k,i,t//n,t%n,:,q],s[k,i,t//n,t%n,:,6])
        for d in row['data'][i]:
            q=d['j'];t=d['t']
            b=null[t] if i==2 else Y[i][0].reshape(2,128,34,4,8)[1,t]
            assert np.allclose(d['h'],b[q,0]) and np.allclose(d['y'],np.r_[b[q,3],b[q+4:q+8,3].mean(0)])
            assert [d['local'],d['ext']]==row['flags'][i][n+t]
    net=Net()
    raw=[];past=[];gains=[[],[],[]];prev=None
    for t,b in enumerate(Y[k%2][0].reshape(-1,34,4,8)[:24]):
        h,_,_,z=b.transpose(1,0,2)
        alt=copy.deepcopy(net)
        future=h.copy();future[6:]=1-future[6:]
        unit=net.units[0]
        p,x,loc,ext=o=net.issue(h)
        assert np.allclose(copy.deepcopy(alt).issue(future)[0][:6],p[:6])
        assert loc==rows[k]['flags'][k%2][t][0] and ext==list(map(verify,gains))
        assert loc[0]==verify(past)
        before=alt.units[0]
        own=np.c_[np.ones(34),h]@before.fast.w
        # Return when gate is shut is masked at the external reader. Use the independent upper replay.
        stream=np.vstack([before.buffer,h])
        m=len(stream)//4
        child=before.up.step(stream[:4*m].reshape(m,4,8).mean(1))[0]
        signal=np.vstack([before.hold,child])[(np.arange(1,35)+len(before.buffer))//4]
        joint=np.c_[np.ones(34),h,signal]@before.slow.w
        for current,u,v in zip(h,own,joint):
            if prev is not None:past.append(np.mean((current-prev[0])**2)-np.mean((current-prev[1])**2))
            prev=u,v
        assert np.isclose(sum(past),unit.gate.total) and unit.gate.n==len(past)
        assert np.allclose(x[0][:,9:],signal*loc[0])
        raw.extend(h)
        for j in (0,4,33):
            for l in (1,2,3):
                n=4**l;end=(34*t+j+1)//n*n
                assert np.allclose(x[5][j,1+8*l:9+8*l],np.mean(raw[end-n:end],0) if end else 0)
        y=np.column_stack([z[:27],sum(z[u:u+27] for u in range(4,8))/4])
        err=((p[8:27,1:5,8:]-y[8:,None,8:])**2).mean(-1)
        for j in range(3):gains[j].extend(err[:,j]-err[:,j+1])
        net.learn(y,o)
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([710,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(6):
    assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
    if i%2:print(i,[(j,np.where(d[:,i,j]<=0)[0].tolist()) for j in [1,3,5,6]])
print('means',v.mean(0).round(7),'lower',a[1::2,:,1].round(7))
print('margin near and far',a[::2,1,1]+.02*v[:,::2,1].mean(0),a[1::2,3,1]+.02*v[:,1::2,3].mean(0))
for i in range(3):
    gates=np.stack([r['flags'][i] for r in rows])
    for f in np.split(gates,2,axis=1):
        print(i,'connected',np.cumprod(f,axis=3).mean((0,1)).round(4),'depth',np.cumprod(f,axis=3).sum(3).mean((0,1)).round(3))
    print('second per slice',np.cumprod(f,axis=3)[:,:,0,1].mean(1).round(2))
