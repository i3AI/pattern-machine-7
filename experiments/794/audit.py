from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
counts=[]
def check(k,w):
    a,v,E,pos,order=scene(k,w)
    m=np.load(here/f'm{k}_{w}.npy')
    assert np.array_equal(m,fit(a,v))
    from pm7.integrated.r794.unit import simple_merge,merge
    n=m.shape[1]
    for _ in range(2):
        cand=np.column_stack([m,-np.ones(len(m),int)])[:,m].reshape(len(m)**2,n)
        m,g=simple_merge(cand);m2,g2=merge(cand)
        assert np.array_equal(m,m2) and np.array_equal(g,g2)
    if not k and w==12:assert np.array_equal(np.load(here/'counts0.npy')[-1],[197136,51914,7475616,3017915])
    assert (np.diff(a,axis=1)!=0).all()
    for j,pred in enumerate(np.load(here/f'raw{k}_{w}.npy')):
        l=(w==12)*2+j;x,p,q,y,src,stay=E[j]
        assert (p[:,:,0]==p[:,:,1]).all()
        assert (pred>=0).all() and (pred<=1).all()
        M=np.tile(np.eye(2,dtype=int),(128,4,1,1));b=np.zeros((128,4,2),int);hist=[]
        for key in np.moveaxis(order[p],2,0):
            b+= (M@np.array([[1,0],[-1,0],[0,1],[0,-1],[0,w-1]])[key][...,None])[...,0]
            M=M@np.where((key==4)[...,None,None],np.array([[0,1],[-1,0]]),np.eye(2,dtype=int))
            hist.append((M.copy(),b.copy()))
        end=pos@M.swapaxes(-1,-2)+b[:,:,None]
        grid=np.full((28,28),-1);off=(28-w)//2;grid[tuple((pos+off).T)]=np.arange(w*w)
        assert np.array_equal(src,grid[end[...,0]+off,end[...,1]+off])
        visible=src>=0
        for mat,origin in hist:
            local=(end-origin[:,:,None])@mat
            visible&=((local>=0)&(local<w)).all(-1)
        assert np.array_equal(visible,stay)
        sheet=sheets(k)[j].reshape(256,2,2,14,14).transpose(0,1,3,2,4).reshape(256,28,28)
        assert np.array_equal(y,sheet[np.arange(128)[:,None,None]+128*(1-j),end[...,0]+off,end[...,1]+off])
        for z,mask in enumerate([None,stay,(src>=0)&~stay]):
            if z==0:
                payoff=np.take_along_axis(y,q[:,None,None],2)[:,:,0]
                pick=np.take_along_axis(pred,q[:,None,None,None],3)[:,:,:,0].argmax(2)
                score=payoff.max(1)[:,None]-np.take_along_axis(payoff,pick,1)
                assert np.allclose(score.mean(0),s[k,l*3])
            else:
                e=(pred-y[:,None])**2
                assert np.allclose(e.transpose(1,0,2,3)[:,mask].mean(1),s[k,l*3+z])
                score=(e*mask[:,None]).sum((2,3))/np.maximum(1,mask.sum((1,2)))[:,None]
            for b,obs in enumerate(r['data'][l*3+z]):
                i=obs['t'];h=obs['q']
                if b:assert i==score[:,0].argmax()
                assert np.array_equal(x[i],obs['x']) and np.array_equal(pred[i,:,:,h],obs['pred']) and np.array_equal(y[i,:,h],obs['true'])
                if z:assert np.array_equal(mask[i,:,h],obs['ok'])

for k,r in enumerate(rows):
    for w in [6,12]:check(k,w)
    counts.append(np.load(here/f'counts{k}.npy'))
print(np.min(counts,0),np.max(counts,0))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([794,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(6));print(a[2::3,1:4,1].round(6))
for i in range(0,12,3):print(i,a[i,1,1:3],a[i,4,1:3],a[i+1,1,1:3],np.flatnonzero(d[:,i,1]<=0),[np.flatnonzero(d[:,i+2,j]<=0) for j in [1,2,3]])
from run import *
for w in (6,12):
 R=[]
 for k in range(12):
    m=np.load(here/f'm{k}_{w}.npy')
    r=np.random.default_rng([794,k,w]);o=r.permutation(5);pos=np.indices((w,w)).reshape(2,-1).T[r.permutation(w*w)]
    lookup={tuple(z):i for i,z in enumerate(pos)}
    ref=np.array([[lookup.get(tuple([b,w-1-a] if op==4 else np.array([a,b])+[[1,0],[-1,0],[0,1],[0,-1]][op]),-1) for a,b in pos] for op in o])
    R.append([((m>=0)&(m==ref)).sum(),((m>=0)&(m!=ref)).sum(),((m<0)&(ref>=0)).sum(),(ref>=0).sum()])
 print(w,np.mean(R,0))

