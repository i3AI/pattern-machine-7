from run import *
R=json.loads((here/'results.json').read_text())
previous=json.loads((here.parent/'464/results.json').read_text())
assert [z['seed'] for z in R]==list(range(43200,43220))
for z,old in zip(R,previous):
    seed=z['seed'];assert seed==old['seed']
    labels,x,y=world(seed);assert np.array_equal(labels,z['labels'])
    changed=y.copy();changed[:,35:]+=100;changed[383:,34]-=5
    alt=forecast(x,changed,old['bank'])
    assert np.allclose(alt[4][:384],z['weights'][:384])
    u=x[:,32:34];v=y[:,32:34];q=x[:,34:]
    h=np.stack([np.linalg.lstsq(np.vstack([a[:32],np.sqrt(.032)*np.eye(8)]),np.vstack([b[:32],np.zeros((8,8))]),rcond=None)[0] for a,b in zip(x,y)])
    opts=np.stack([h*0]+[h@w for w in old['bank']],1)
    err=((u[:,None]@opts-v[:,None])**2).sum(3)
    ix=err.sum(2).argmin(1);first=err[:,:,0].argmin(1)
    ok=err[np.arange(len(x)),first,1]<err[:,0,1]
    assert np.array_equal(ix,z['idx']) and np.array_equal(ok,z['ok'])
    prior=opts[np.arange(len(x)),ix]
    def adjust(m):
        return q@(m+u.transpose(0,2,1)@np.linalg.solve(u@u.transpose(0,2,1)+2*np.eye(2),v-u@m))
    b=adjust(h*0);d=adjust(prior)-b;valid=adjust(opts[np.arange(len(x)),first]*ok[:,None,None])
    xx=np.zeros((4,4));xy=np.zeros(4);g=[]
    for i,(a,c) in enumerate(zip(u@prior,v)):
        A,C=a.ravel(),c.ravel();n,m=np.linalg.norm(A),np.linalg.norm(C)
        f=np.array([1,A@C/max(n*m,1e-12),np.linalg.norm(A-C)**2/(n*n+m*m),min(n,m)/max(n,m)])
        w=np.linalg.solve(xx+.008*max(i,1)*np.eye(4),xy)
        if i==256:frozen=w.copy()
        g.append(np.clip([f@w,xy[0]/(xx[0,0]+.008*max(i,1)),f@(frozen if i>=256 else w)],0,1))
        assert np.allclose(w,z['beta'][i]) and np.allclose(f,z['features'][i])
        xx+=np.outer(f,f)*(d[i,0]@d[i,0]);xy+=f*(d[i,0]@(y[i,34]-b[i,0]))
    assert np.allclose(g,z['weights'])
    l,c,f=np.array(g).T
    t=y[:,35:];a=b[:,1:];e=d[:,1:]
    o=np.clip(((t-a)*e).sum((1,2))/np.maximum((e**2).sum((1,2)),1e-12),0,1)
    assert np.allclose(o,z['oracle'])
    p=np.stack([a+e*l[:,None,None],a,a+e,a+.5*e,a+e*c[:,None,None],valid[:,1:],a+e*o[:,None,None],a+e*f[:,None,None]],1)
    loss=((p-t[:,None])**2).mean(3)
    assert np.allclose(loss[:,:,0],z['first']) and np.allclose(loss.mean(2),z['loss'])
    for r in z['examples']:
        i=r['i'];assert np.array_equal(x[i],r['x']) and np.array_equal(y[i],r['y']) and np.allclose(p[i],r['pred'])
        assert np.allclose(b[i,0]+l[i]*d[i,0],r['teach'])
    for key,val in score(loss.mean(2),labels).items():assert np.allclose(z[key],val)
    print(seed,np.where(np.logical_not(z['tests']))[0],z['simple'],z['complexity'])
for key in ['passes','tests','simple','complexity']:print(key,np.sum([z[key] for z in R],0))
a=np.array([z['means'] for z in R]);print('means',a.mean(0).round(4),'sd',a.std(0).round(4))
for j in range(6):
    def get(key):return np.concatenate([np.array(z[key])[windows(np.array(z['labels']))[j]] for z in R])
    L=get('loss')
    print(j,len(L),'first',get('first').mean(0).round(4),'gain',get('weights').mean(0).round(4),'harm',sum(L[:,0]>L[:,1]+1e-10),'help',sum(L[:,0]<L[:,1]-1e-10))
