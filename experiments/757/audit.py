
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
    assert abs(D@L).max()<1e-10 and np.allclose((D**2).sum(1),1)
    assert np.allclose((D[:119]*D[1:120]).sum(1),0,atol=.46)
    assert np.array_equal(age,A) and np.array_equal(r['events'][5],np.flatnonzero(age==0)[1:]//8)
    assert np.array_equal(r['events'][4],np.arange(16,len(y)//8,16))
    if k==0:
        F,C,x,z,Y,*_=stream(k)
        assert np.allclose(Y,y) and np.array_equal(x,np.random.default_rng([757,k,1]).normal(size=x.shape))
        for pair in r['data']:
            for o in pair:assert np.allclose(o['x'],x[o['i']]) and np.allclose(o['z'],z[o['i']])
    for l,name in enumerate(names):
        if k==0:
            ev=[];b=Control(F,C,name,ev).unit;history=[]
            for t in range(len(y)//8):
                J=np.arange(8*t,8*t+8)
                old=b.live.b.copy()
                q,_,u=b.issue(z[J].reshape(-1,72),t,t>0 and seq[8*t]!=seq[8*t-8])
                assert np.allclose(q.reshape(8,2,4),p[J,l]) and np.allclose(w[J,l],u)
                subset=(J,0,a[J,l,0])
                b.learn(z[subset],y[subset]+noise[J],t)
                if ev and ev[-1]==t:
                    history.append(old)
                    if len(history) in (6,60,110) and name not in ('Copy','Pool'):
                        X,Y=np.stack(history[:-1]),np.stack(history[1:])
                        if name=='Reverse':X,Y=Y,X
                        assert np.allclose(b.slow.b,C@X.T@np.linalg.solve(X@C@X.T+.5*np.eye(len(X)),Y))
            assert ev==r['events'][l]
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([757,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5),a[[0,1,4,7],:,1:4].round(5))
print(np.mean([[len(e) for e in r["events"]] for r in rows],0))
for j in range(1,6):print(j,np.flatnonzero(d[:,1,j]<=0))
