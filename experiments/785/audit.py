from run import *
import copy
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    x,_=source(k);q=np.random.default_rng([783,k]).random(x.shape).argsort(1)
    for tag in ['a','p']:
        old=np.load(here.parent/f'783/{tag}{k}.npy')[:,3]
        assert old.tobytes()==np.load(here/f'{tag}{k}.npy').tobytes()
    a=np.load(here/f'a{k}.npy')
    raw=np.load(here/f'raw{k}.npy')
    assert raw.shape==(15,525,55)
    for j,b in enumerate(raw):
        t=b[:,0].astype(int);h=2**(j%3)
        assert (t%4==3).all() and ((t+h)//64==t//64).all() and (t//4480==j//3).all() and (t%4480>=2240).all()
        Q=q[t+h,:4];assert np.array_equal(Q,b[:,1:5])
        w=b[:,5:21].reshape(-1,4,4);f=b[:,21:41].reshape(-1,5,4)
        assert (abs(w)==.5).all() and (w.sum(2)==0).all()
        assert ((w@w.transpose(0,2,1)==1).sum(2)==1).all()
        pick=(f@w.transpose(0,2,1)).argmax(2);y=x[(t+h)[:,None],Q]
        assert np.array_equal(pick,b[:,41:46]) and np.array_equal(y,b[:,46:50])
        z=(w*y[:,None]).sum(2)
        e=z.max(1)[:,None]-np.take_along_axis(z,pick,1)
        assert np.max(abs(e-b[:,-5:]))<1e-14 and np.allclose(e.mean(0),s[k,j])
        for obs,i in zip(r['data'][j],[0,b[:,-5].argmax()]):
            assert obs['t']==t[i] and np.array_equal(obs['f'],f[i]) and np.array_equal(obs['y'],y[i])
            I=np.arange(t[i]-1,t[i]+1)
            assert np.array_equal(obs['x'],x[I[:,None],a[I]])
    u=Reader();c=Controls()
    for t in range(0,256,64):
        A=a[t:t+64];V=x[t+np.arange(64)[:,None],A]
        assert np.array_equal(A,u.act(q[t:t+64],'Random' if t==0 else 'Goal'))
        if t==192:
            b=copy.deepcopy(u);cc=copy.deepcopy(c);change=V.copy();change[32:]=1-change[32:]
            b.infer(q[t:t+64],A,change);ctrl=cc.step(A,change)
        u.infer(q[t:t+64],A,V);out=c.step(A,V)
    for j in range(3):assert np.array_equal(b.v[31+2**j,:,j],u.v[31+2**j,:,j]) and np.array_equal(ctrl[j][:32],out[j][:32])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([785,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5));print(a[:,1:,1].round(5))
for i in range(6,15):print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in [2,3,4]])
