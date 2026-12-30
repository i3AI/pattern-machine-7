from run import *
from pm7.integrated.r708.unit import Level
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
a=np.array(json.loads((here/'estimates.json').read_text()))
assert s.shape==(12,2,2,68,2,8)
for k,row in enumerate(rows):
    counts=np.array(row['counts'])
    assert np.all(counts[:,:,1]==np.array([4352,1088]))
    for name,v,idx in [('cost',1,slice(None)),('first',0,slice(None)),('early',1,slice(8)),('late',1,slice(34,None))]:
        assert np.allclose(row[name],s[k,:,v,idx].mean(1).reshape(4,8))
    Y=streams(k)
    for i,pair in enumerate(row['data']):
        for ex in pair:
            t,j=ex['t'],ex['j']
            x=Y[i][0].reshape(2,68,256,8)[1,t]
            assert np.allclose(ex['x'],x[j]) and np.allclose(ex['future'],x[j+1:j+17])
            assert np.allclose(ex['y'],[x[j+1],x[j+9:j+17].mean(0)])
            for lo,hi in ex['events']:assert set(hi)<=set(lo)
    net=Net()
    for b in Y[0][0].reshape(-1,256,8)[:5]:net.step(b)
    z=b.copy();z[97:]=1-z[97:]
    alt=copy.deepcopy(net)
    p,y,xx,n,tr=net.step(b)
    q,_,zz,_,tt=alt.step(z)
    assert np.allclose(p[:97],q[:97])
    for e,f in zip(xx,zz):assert np.allclose(e[:97],f[:97])
    for t in range(16,240):
        assert np.array_equal(xx[7][t,1:],np.concatenate([b[t-lag] for lag in (0,1,4,16)]))
        if t>=64:assert np.allclose(xx[6][t,9:],xx[0][t-64,9:])
    for mode in ('sum','peak','periodic'):
        lvl=Level(mode)
        rng=np.random.default_rng([708,k])
        x=rng.normal(size=(512,8));e=rng.normal(size=x.shape)
        ids,m=lvl.events(x,e)
        start=0;ref=[]
        for j in range(len(x)):
            v=e[start:j+1].sum(0) if mode=='sum' else e[j]
            threshold=2*np.exp(.04*(len(ref)-.25*j))
            fire=(j-start==3) if mode=='periodic' else (j-start==15 or v@v>threshold)
            if fire:
                assert np.allclose(m[len(ref)],x[start:j+1].mean(0))
                ref.append(j);start=j+1
        assert ref==ids.tolist()
v=s[:,:,1].mean(2).reshape(12,4,8)
idx=np.random.default_rng([708,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(4):
    assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
    if i%2:print(i,'losses',[(j,np.where(d[:,i,j]<=0)[0].tolist()) for j in [1,2,3,4,5,6,7]])
print('means',v.mean(0).round(7),'lower',a[1::2,1:,1].round(7))
print('retention',a[::2,4,1]+.02*v[:,::2,4].mean(0))
print('counts',np.array([r['counts'] for r in rows]).mean(0))
print('early late',*[s[:,:,1,t,1].mean((0,2)).round(6) for t in [slice(8),slice(34,None)]])
