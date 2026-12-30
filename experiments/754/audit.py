from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    seq,age,noise,rand=load('time').T
    y=load('truth');p=load('pred');w=load('weights');a=load('actions')
    assert np.array_equal(load('first'),np.load(here.parent/'753'/f'actions{k}.npy')[:,[0,1,4,5]])
    assert np.array_equal(p[seq<64,1],p[seq<64,2])
    assert np.array_equal(np.flatnonzero(age==0),r['starts'])
    assert np.array_equal(load('cuts')[:,5]-load('cuts')[0,5],seq[::8])
    assert np.array_equal(load('practice'),np.load(here.parent/'753'/f'practice{k}.npy'))
    picks=p.argmax(3);picks[:,4,0]=rand
    assert np.array_equal(picks,a)
    R=np.stack([y[:,h].max(1)[:,None]-y[np.arange(len(seq))[:,None],h,a[:,:,h]] for h in range(2)])
    m=((p[:,:,1]-y[:,None,1])**2).mean(2)
    for i,t in enumerate(slices(seq,age)):
        assert np.allclose(s[k,3*i:3*i+3],np.vstack([R[:,t].mean(1),m[t].mean(0)]))
        for o in r['data'][i]:
            j=o['i'];assert t[j] and np.allclose(o['pred'],p[j]) and np.allclose(o['true'],y[j]) and np.array_equal(o['pick'],a[j])
        assert np.isclose(R[0,j,0],R[0,t,0].max())
    if k==0:
        net,u,m,mu,D,F,C,xx,zz,yy,eps,ss,aa,log,rr=stream(k)
        U=positions(F);assert np.isclose(((U@F)*U).sum(1).mean(),1.)
        b=Actor(F,C,'Act');saved=load('first')[:,0,0]
        for j in range(0,len(ss),8):
            J=np.arange(j,j+8);ix=(J,0,saved[J])
            b.learn(j//8,zz[ix],yy[ix]+eps[J])
        actors=[b,copy.deepcopy(b),Actor(F,C,'Act')]
        off=0
        for l,(x,Z,Y,N,S,A,R) in enumerate(domains(k,net,u,m,mu,D,F)):
            if not l:
                paused=actors[1];actors[1]=Actor(F,C,'Act')
                I,ref,scale=digits(k);assert np.allclose(Y,(I[S[:,None,None],x]-ref[x])/scale)
            else:actors=[actors[0],paused,Actor(F,C,'Act')]
            assert np.allclose(Y,y[off:off+len(S)])
            for j in range(0,len(S),8):
                J=np.arange(j,j+8);t=(len(ss)+off+j)//8
                for b,actor in enumerate(actors):
                    guess=actor.unit.issue(Z[J].reshape(-1,72),t)[0]
                    assert np.allclose(guess,p[J+off,b].reshape(-1))
                    ix=J,0,a[J+off,b,0]
                    actor.learn(t,Z[ix],Y[ix]+N[J])
                    assert len(actor.unit.memory)<=48
            off+=len(S)
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([754,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0)[::3].round(5),v.mean(0)[1::3].round(5))
for i,j in [(0,4),(15,4),(1,2),(16,2),(10,2),(10,1),(4,1),(7,1),(1,3),(16,3)]:
 print(i,j,a[i,j,:3].round(6),np.flatnonzero(d[:,i,j]<=0))
x=d[:,10,2]-d[:,10,1];print('split vs fresh',x.mean(),np.quantile(x[idx].mean(1),[.025,.975]))
print('image cuts',[(np.load(here/f'cuts{k}.npy')[r['starts'][64]//8-1,0]-np.load(here/f'cuts{k}.npy')[0,0]) for k,r in enumerate(rows)])

