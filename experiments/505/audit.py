from run import *
from pm7.integrated.r505.questions import fit
def check(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-8)
rows=json.loads((here/'results.json').read_text())
traces=np.load(here/'traces.npy')
for k,r in enumerate(rows):
    v=traces[k]
    X=v[768:,192:200];Y=v[768:,200:]
    target=v[:,128:192]
    Q,R=np.linalg.qr(np.random.default_rng([505,k,2]).normal(size=(64,8)))
    Q*=np.sign(R.diagonal())
    rng=np.random.default_rng([505,k,1])
    times=np.r_[768,768+np.cumsum([128+rng.integers(192,321) for _ in range(863)])]
    if k in (0,23):
        x,tt,_=world(k)
        check(tt,times)
        for i,t in enumerate(times):
            s=t+128
            check(v[i,192:],x[s:s+2].ravel())
            check(v[i,64:128],np.mean([np.outer(x[j],x[j+1]) for j in range(t-32,t)],0).ravel()*4)
            check(target[i],np.mean([np.outer(x[j],x[j+1]) for j in range(s,s+16)],0).ravel())
        assert np.all(np.diff(times)>=320)
    for b,n in zip(r['blocks'],[48,768]):
        outputs=[];maps=[];messages=[]
        for raw in (v[:,:64],v[:,64:128]):
            versions=list(fit(raw[:n],target[:n],Q,n))
            x=raw[:n]-raw[:n].mean(0)
            xy=x.T@(target[:n]-target[:n].mean(0))
            for j,(mu,P,W) in enumerate(versions):
                check(P.T@P,np.eye(P.shape[1]))
                if j<2:
                    m=xy@xy.T if j==0 else x.T@x
                    check(np.linalg.eigh(m)[1][:,-8:]@np.linalg.eigh(m)[1][:,-8:].T,P@P.T)
                msg=(raw[768:]-mu)@P;messages.append(msg)
                train=np.column_stack([np.ones(n),x@P])
                w=np.linalg.lstsq(np.vstack([train,np.eye(train.shape[1])]),np.vstack([target[:n],np.zeros((train.shape[1],64))]),rcond=None)[0]
                check(w,W.T)
                maps.append((np.column_stack([np.ones(96),msg])@w).reshape(96,8,8))
        maps.append(np.tile(target[:n].mean(0).reshape(8,8),(96,1,1)))
        outputs=(X[None,:,None]@np.stack(maps))[:,:,0]
        err=((outputs-Y)**2).mean(2)
        check(err.mean(1),b['cost'])
        for e,i in zip(b['samples'],[0,95,int((err[0]-err[3]).argmax())]):
            assert i==e['i'] and times[768+i]==e['t']
            check(e['x'],X[i]);check(e['y'],Y[i])
            check(e['target'],target[768+i].reshape(8,8));check(e['out'],outputs[:,i]);check(e['err'],err[:,i])
            check(e['mat'],np.stack(maps)[:,i]);check(np.array(e['w'])@e['fast'],X[i]@v[768+i,:64].reshape(8,8)/4)
            for h,z in enumerate(messages):check(z[i],e['inputs'][h])
    if k%6==5:print(k,flush=True)
z=json.loads((here/'estimates.json').read_text())
c=np.array([[b['cost'] for b in r['blocks']] for r in rows])
check(c.mean(0),z['cost'])
idx=np.random.default_rng([505,3]).integers(0,24,(50000,24))
for i in range(9):
    for j in range(9):
        a=100*(c[:,:,j]-c[:,:,i])/c[:,:,j]
        for h,d in enumerate([a[:,0],a[:,1],a[:,1]-a[:,0]]):
            check([d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),(d>0).sum(),d.min(),d.argmin()],z['effects'][h][i][j])
print('verified training prefixes only, independent subspaces, paired trials, direct fits, all costs and intervals')
