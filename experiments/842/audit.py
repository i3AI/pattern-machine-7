from run import *
rows=json.loads((here/'results.json').read_text())
recovered=[]
for k,r in enumerate(rows):
    d=dict(np.load(here/f'raw{k}.npz'))
    practice,wire,test,x,m,pos,sign,order=stream(k)
    a,b,u,v,cmd=practice
    assert len(set(cmd))==12 and ((test.sum(1)%2)==1).all()
    assert (m.sum(2)==6).all() and (u.sum(1)==6).all() and (v.sum(1)==6).all()
    recovered.append((wire.argmax(2)==d['c'][:4].argmax(2)).sum())
    for i in range(12):
        sel=(cmd==i)&u[:,i]&v[:,0]
        assert np.allclose(np.corrcoef(a[sel,i],b[sel,0])[0,1],d['c'][i,0,i])
    if k==0:
        with np.load(here.parent/'841/raw0.npz') as z:
            alt=planning(z,np.where(m,x,15),m,d['c'],test,compose(wire,test))
            for name in alt:assert np.array_equal(alt[name],d[name])
            alt=planning(z,x[:150],m[:150],d['c'],test,compose(wire,test))
            for name in ['F','S','M']:assert np.array_equal(alt[name],d[name][:150])
    src=np.stack([wire[i].argmax(1)[wire[j].argmax(1)[pos]] for i,j in test],1)
    assert np.array_equal(src,d['maps'][7].argmax(2)[:,pos].T)
    for j in range(3):
        ix=np.r_[np.arange(128*j,128*j+127),np.arange(384+128*j,511+128*j)]
        for l,t in enumerate([x[:,0],x.mean(1)]):
            y=t[(ix+1)[:,None],src[ix]]
            p=d['P'][ix];s=sign[ix,None]
            choice=d['choice'][ix]
            assert np.allclose(np.take_along_axis(p,choice[:,:,None],2)[:,:,0]*s,(p*s[:,:,None]).max(2))
            reg=(s*y).max(1)[:,None]-s*y[np.arange(len(ix))[:,None],choice]
            for h,e in enumerate([reg,((p-y[:,None])**2).mean(2)]):
                n=4*j+2*l+h
                assert np.allclose(e.mean(0),r['cost'][n])
                for ex in r['data'][n]:
                    i=ex['i'];z=list(ix).index(i)
                    assert np.array_equal(ex['truth'],y[z]) and np.array_equal(ex['pred'],p[z])
                    assert np.allclose((np.array(ex['maps'])*np.array(ex['inp'])[:,None]).sum(2),p[z])
print('recovered',recovered)
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([842,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5))
for h in range(12):
    print(h,[(i,round(float(a[h,i,1]),5),round(float(a[h,i,2]),5)) for i in range(1,7)],np.flatnonzero(d[:,h,1]<=0))
