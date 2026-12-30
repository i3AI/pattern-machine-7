quality=[]
from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    seq,age,noise,runs,pos=load('time').T
    y=load('truth');p=load('pred');w=load('weights');a=load('actions')
    assert np.array_equal(load('practice'),np.load(here.parent/'751'/f'practice{k}.npy'))
    picks=p.argmax(3)
    assert np.array_equal(picks,a)
    R=np.stack([y[:,h].max(1)[:,None]-y[np.arange(len(seq))[:,None],h,a[:,:,h]] for h in range(2)])
    m=((p[:,:,1]-y[:,None,1])**2).mean(2)
    for i,t in enumerate(slices(seq,age,runs,pos)):
        assert np.allclose(s[k,3*i:3*i+3],np.vstack([R[:,t].mean(1),m[t].mean(0)]))
        for o in r['data'][i]:
            j=o['i'];assert t[j] and np.allclose(o['pred'],p[j]) and np.allclose(o['true'],y[j]) and np.array_equal(o['pick'],a[j])
        assert np.isclose(R[0,j,0],R[0,t,0].max())
    L=world746(k)[1];S,A,Runs,Pos,D=timeline(k,L)
    assert np.array_equal(S,seq) and np.array_equal(Runs,runs) and np.array_equal(Pos,pos)
    fam=runs[age==0]%2
    assert abs(D@L).max()<1e-10 and abs((D@D.T)[fam[:,None]!=fam]).max()<1e-10
    if k==0:
        F,C,x,z,Y,*_=stream(k)
        assert np.allclose(Y,y) and np.array_equal(x,np.random.default_rng([756,k,1]).normal(size=x.shape))
        for pair in r['data']:
            for o in pair:assert np.allclose(o['x'],x[o['i']]) and np.allclose(o['z'],z[o['i']])
    for l,name in enumerate(names):
        rng=np.random.default_rng([755,k]);tags=np.zeros(48);prev=0
        for n,(t,slot,g,b) in enumerate(r['events'][l],1):
            assert slot==(n-1 if n<=48 else rng.integers(n))
            if slot<48:tags[slot]=runs[4*(prev+t)]%2
            prev=t
            same=tags[:len(b)]==runs[t*8]%2
            if name=='Named':assert np.array_equal(b,same if same.any() else np.ones(len(b)))
            if name=='Slow':
                assert len(set(np.array(g)[np.array(b)>0]))==1
                if runs[t*8]>=4 and pos[t*8]>=3:quality.append(np.average(same,weights=b))
        if k==0:
            ev=[];b=Control(F,C,name,k,ev,runs%2).unit
            for t in range(len(y)//8):
                J=np.arange(8*t,8*t+8)
                q,_,u=b.issue(z[J].reshape(-1,72),t)
                assert np.allclose(q.reshape(8,2,4),p[J,l]) and np.allclose(w[J,l],u)
                subset=(J,0,a[J,l,0])
                b.learn(z[subset],y[subset]+noise[J],t)
            assert ev==r['events'][l]
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([756,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5),a[[0,1,4,7],:,1:4].round(5))
print(np.mean(quality))
for j in range(1,6):print(j,np.flatnonzero(d[:,1,j]<=0))
