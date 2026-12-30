from run import *
from pm7.integrated.r757.unit import Control
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    seq,age,noise=load('time').T;ids=seq[7::8].astype(int)
    y=load('truth');p=load('pred');a=load('actions')
    assert np.array_equal(a,load('acting').argmax(2))
    assert np.array_equal(load('practice'),np.load(here.parent/'751'/f'practice{k}.npy'))
    assert np.array_equal(p[:,0,0],p[:,0,1]) and np.all(np.isnan(y[ids>=158]))
    for i in range(4):
        t=(ids<40) if i>=2 else (ids>=80)&(ids<158)
        j=i%2;target=y[:,j];picks=p[:,j].argmax(2)
        R=target.max(1)[:,None]-target[np.arange(len(ids))[:,None],picks]
        assert np.allclose(s[k,i],R[t].mean(0))
        for o in r['data'][i]:
            h=o['i'];assert t[h] and np.allclose(o['pred'],p[h,j]) and np.allclose(o['true'],target[h]) and np.array_equal(o['pick'],picks[h])
        assert np.isclose(R[h,0],R[t,0].max())
    if k==0:
        F,C,z,Y,e,q,_,_,net,u,m,mu,D=stream(k)
        assert np.array_equal(q,seq) and np.array_equal(e,noise) and np.allclose(Y,load('effects'))
        x,w,fee,Z,H=contracts(k,len(ids),net,u,m,mu)
        ev=[];actor=Control(F,C,'Forward',ev);log=load('acting')
        for t,i in enumerate(ids):
            sl=slice(8*t,8*t+8);g,b,h=actor.choose(t,z[sl],None)
            assert np.allclose(b,log[sl])
            ix=(np.arange(t*8,t*8+8),0,g[:,0])
            actor.learn(t,z[ix],Y[ix]+noise[sl])
            B=actor.unit.live.b;M=actor.unit.slow.b
            for j in range(2):
                if i>=158:continue
                B=B@M
                assert np.allclose(Z[t]@B-fee[t],p[t,j,0])
                assert np.allclose(H[t]@D[i+j+1]-fee[t],y[t,j])
        assert ev==r['events']
        for pair in r['data']:
            for o in pair:
                t=o['i'];assert np.allclose(o['x'],x[t]) and np.allclose(o['a'],w[t]) and np.allclose(o['z'],Z[t])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([758,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5),a[:2,:,1:4].round(5))
for j in range(1,6):print(j,np.flatnonzero(d[:,1,j]<=0))
