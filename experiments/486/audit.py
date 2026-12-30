from run import *
from pm7.integrated.r485.combined import stream
from pm7.integrated.r486.scaled import nearest
import pickle
def check(a,b):
    np.testing.assert_allclose(a,b,atol=2e-8,rtol=2e-8)
def controls():
    rng=np.random.default_rng(486)
    for n in [1,11,12,13,128,2048]:
        for d in [rng.random((32,n)),rng.integers(0,4,(32,n))]:
            check(nearest(d),d.argsort(1,kind='stable')[:,:12])
    s,m,d=[np.stack(a) for a in zip(*(world(k) for k in seeds[:2]))]
    x=np.where(m,s,np.nan)
    slots=d.copy();slots[:,:512]=np.arange(512)
    unit=Learner(2,512)
    for i,(p,tr) in enumerate(stream(x[:,:1100],slots)):
        if i==519:
            c=copy.deepcopy(unit)
            v,_=c.step(-x[:,i],d[:,i-4])
        z,t=unit.step(x[:,i],d[:,max(0,i-4)])
        if i==519:check(z[:,0],v[:,0])
        check(z,p[:,:,[0,1,3,5]])
        check(np.stack(t,1).reshape(2,2,6,8).swapaxes(0,1),tr[:,:2])
    saved=pickle.dumps(unit)
    probe(unit,x,s,m,d)
    assert pickle.dumps(unit)==saved
    print('485 reference, ties, current exclusion and isolation verified',flush=True)
def verify():
    rows=json.loads((here/'results.json').read_text())
    ref=json.loads((here/'estimates.json').read_text())
    assert [r['seed'] for r in rows]==seeds
    Z=np.zeros((16,2,3,2,4));E=Z.copy()
    for j,row in enumerate(rows):
        s,m,d=world(row['seed'])
        assert np.all(m.sum(1)==6) and (m==m[::4].repeat(4,0)).all()
        a=np.frombuffer((here.parent/'434/code.txt').read_bytes(),np.uint8)[163840+17408*j:163840+17408*(j+1)]
        check(np.packbits(np.vstack([s[:32768].reshape(16,2048,8)[:,1024:].reshape(-1,8),s[-2048:].reshape(2,1024,8)[:,512:].reshape(-1,8)])>0),a)
        for c,batch in enumerate(row['scores']):
            for t,q in enumerate(batch):
                assert q['age']==ages[t] and q['size']==sizes[c]
                assert q['scans']==sum(min(sizes[c],max(0,i-3)) for i in range(ages[t]))
                v=np.array(q['visits']);b=np.array(q['early'])
                check(v[...,2:],np.array(row['scores'][0][t]['visits'])[...,2:])
                check(b[...,2:],np.array(row['scores'][0][t]['early'])[...,2:])
                for k in [0,1]:
                    Z[j,c,t,k]=v[k::2,1].mean(0)
                    E[j,c,t,k]=b[2+k,1]
                for e in q['examples']:
                    i=32768+e['i'];check(e['truth'],s[i]);check(e['mask'],m[i])
                    p=np.array(e['p']);check(p[1][:,m[i]],np.tile(s[i,m[i]],(4,1)))
                    for u,(fast,slow,w,base,mem,g) in enumerate(np.array(e['trace'])):
                        check(base,fast*(1-w)+slow*w);check(p[0,u],base*(1-g)+mem*g)
        assert row['capacity']==bool(np.mean(Z[j,1,2,:,0]/Z[j,0,2,:,0])<1)
        assert row['feedback']==bool(np.mean(Z[j,1,2,:,0]/Z[j,1,2,:,1])<1)
    idx=np.random.default_rng([486,2]).integers(0,16,(50000,16))
    weights=np.array([np.bincount(r,minlength=16) for r in idx])/16
    def verify_stat(k,x):
        b=np.c_[x,x.mean(1)]
        q=np.quantile(weights@b,[.025,.975],axis=0)
        check(ref.pop(k),np.c_[b.mean(0),q.T,(b>0).sum(0),b.min(0)])
    gaps=100*(Z[:,0,:,:,0]-Z[:,1,:,:,0])/Z[:,0,:,:,2]
    verify_stat('interaction',gaps[:,2]-gaps[:,0])
    for t in range(3):
        verify_stat('gap'+str(t),gaps[:,t])
        for key,v in [('capacity',Z),('early',E)]:
            a=v[:,0,t,:,0];verify_stat(key+str(t),100*(a-v[:,1,t,:,0])/a)
        for c in range(2):
            for j,key in enumerate(['Late','Pair','Flat'],1):
                a=Z[:,c,t,:,j];verify_stat(key+str(c)+str(t),100*(a-Z[:,c,t,:,0])/a)
    for c in range(2):
        for j in range(4):verify_stat('age'+str(c)+str(j),Z[:,c,0,:,j]-Z[:,c,2,:,j])
    assert not ref
    print('all statistics, probes, controls, decisions verified')
if __name__=='__main__':
    controls()
    if len(sys.argv)==1:verify()
