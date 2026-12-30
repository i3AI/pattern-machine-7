from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    seq,noise=load('time').T;ids=seq[7::8].astype(int)
    y=load('truth');p=load('pred');a=load('actions');b=load('acting')
    assert np.array_equal(a,b.argmax(2)) and np.all(p[:,2]==0)
    assert np.array_equal(load('practice'),np.load(here.parent/'751'/f'practice{k}.npy'))
    assert np.allclose(b[seq<80],np.load(here.parent/'758'/f'acting{k}.npy')[:sum(seq<80)])
    assert np.allclose(p[ids<80,0],p[ids<80,4])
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
        ev=[];life=Life(F,C,ev)
        for t,i in enumerate(ids):
            sl=slice(t*8,t*8+8)
            A,P,W,V=life.step(t,z[sl],Y[sl],e[sl],0)
            assert np.allclose(P,b[sl]) and np.allclose(V[0],p[t,0])
        assert ev==r['events']
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([759,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5),a[:2,:,1:4].round(5))
print(np.mean([r['live'] for r in rows],0))
for i in range(2):
    for j in [1,2,3,4]:print(i,j,np.flatnonzero(d[:,i,j]<=0))
