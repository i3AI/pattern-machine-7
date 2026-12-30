from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    seq,noise=load('time').T;ids=seq[7::8].astype(int)
    y=load('truth');p=load('pred');a=load('actions');b=load('acting')
    assert np.array_equal(a,b.argmax(2))
    assert np.array_equal(load('practice'),np.load(here.parent/'751'/f'practice{k}.npy'))
    keys=load('context')
    assert np.allclose(keys[:,1],np.cos(np.random.default_rng([760,k,2]).uniform(0,np.pi/2,len(ids))))
    assert np.allclose(p[ids<80,1],p[ids<80,4])
    R=y.max(1)[:,None]-y[np.arange(len(y))[:,None],p.argmax(2)]
    for i,(l,h) in enumerate([(140,200),(200,210),(210,239),(60,79),(80,140)]):
        t=(ids>=l)&(ids<h)
        if 80<=l<200:t&=ids%10!=9
        assert np.allclose(s[k,i],R[t].mean(0))
        for o in r['data'][i]:
            j=o['i']//8;assert t[j] and np.allclose(o['pred'],p[j]) and np.allclose(o['true'],y[j]) and np.array_equal(o['pick'],p[j].argmax(1))
        assert np.isclose(R[j,0],R[t,0].max())
    if k==0:
        F,C,_,q,z,Y,e,f,x,pix=stream(k)
        assert np.array_equal(q,seq) and np.array_equal(e,noise) and np.allclose(Y,load('effects')) and np.allclose(f[7::8],y)
        I,ref,scale=digits(k);idx=np.flatnonzero((ids>=80)&(ids<200)&(ids%10!=9))
        pos=pix[8*idx+7-sum(seq<80),1];d=ids[idx]-80
        orig=pos//14*14+(pos%14-2*(1+d[:,None]%10))%14
        assert np.allclose(y[idx],((I-ref)/scale)[d[:,None]//10,orig])
        ev=[];life=Life(F,C,ev,k);hist=[];keys0=[]
        for t,i in enumerate(ids):
            sl=slice(t*8,t*8+8)
            A,P,W,V=life.step(t,z[sl],Y[sl],e[sl],0)
            assert np.allclose(P,b[sl]) and np.allclose(V[0],p[t,0])
            assert np.allclose(life.lastkey,keys[t])
            if ev and ev[-1]==t:
                hist.append(life.actor.unit.memory[-1]);keys0.append(keys[t-1,0])
                if len(hist) in [24,160,220]:
                    c=np.array(keys0[:-1])[:,None];U=np.stack(hist[:-1])
                    X=np.column_stack([U*c,U*np.sqrt(1-c*c)]);K=np.kron(np.eye(2),C)
                    M=K@X.T@np.linalg.solve(X@K@X.T+.5*np.eye(len(X)),np.stack(hist[1:]))
                    assert np.allclose(life.maps[0].b,M)
        assert ev==r['events']
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([760,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5),a[:2,:,1:4].round(5))
print(np.mean([r['live'] for r in rows],0))
for i in range(2):
    for j in [1,2,3,4,5]:print(i,j,np.flatnonzero(d[:,i,j]<=0))
