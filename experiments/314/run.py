from pathlib import Path
import numpy as np,sys,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.spatial_v1 import Spatial,neighbors
def field(rng,n,events):
    lengths=rng.integers(20,53,events)
    if n==12:
        seq=np.repeat(np.concatenate([rng.permutation(4) for _ in range(events//4)])[:,None],12,axis=1)
    else:
        seq=np.stack([np.roll(np.repeat(rng.permutation(4),12),rng.integers(n)) for _ in range(events)])
    labels=np.repeat(seq,lengths,axis=0)
    starts=np.cumsum(lengths)-lengths
    age=np.arange(len(labels))-np.repeat(starts,lengths)
    z=np.empty((len(labels)+1,n));z[0]=rng.normal(0,.5,n)
    noise=rng.normal(0,.5*np.sqrt(1-.98**2),labels.shape)
    for t,rule in enumerate(labels):
        x=z[t]
        z[t+1]=.98*np.choose(rule,[np.roll(x,1),np.roll(x,-1),x,-x])+noise[t]
    truth=np.array([[1,0,0],[0,0,1],[0,1,0],[0,-1,0]])
    assert np.allclose(.98*(neighbors(z[:-1])*truth[labels]).sum(2),z[1:]-noise)
    return z,labels,age,lengths

def run(s):
    rng=np.random.default_rng(s)
    net=Spatial();counts=np.zeros((8,4),int)
    z,d,age,_=field(rng,12,160)
    for x,y,r in zip(z,z[1:],d):
        counts[net.learn(x,y,r[0]),r[0]]+=1
    names=counts.argmax(1)
    frozen=[b.maps().copy() for b in (net.bank,net.teacher)]
    row=dict(seed=s,counts=counts,slots=net.bank.size,weights=frozen[0][:,:,0])
    for tag,n,num in [('large',48,100),('small',12,40)]:
        z,l,age,lengths=field(rng,n,num)
        perm=rng.permutation(n)
        pred,slots=net.predict(z,l,perm)
        assert np.allclose(pred[:50],net.predict(z[:51],l[:50],perm)[0])
        for t in [2,49,100]:
            h=neighbors(z[max(0,t-4):t])[:,1]
            y=z[max(0,t-4)+1:t+1,1]
            w=np.linalg.lstsq(np.vstack((h,np.sqrt(.05)*np.eye(3))),np.r_[y,0,0,0],rcond=None)[0]
            assert np.isclose(pred[t,2,1],neighbors(z[t])[1]@w)
            losses=((h@row['weights'].T-y[:,None])**2).sum(0)
            assert slots[t,1]==losses.argmin()
        assert all(np.array_equal(b.maps(),f) for b,f in zip((net.bank,net.teacher),frozen))
        loss=((pred-z[1:,None])**2).transpose(0,2,1)
        edge=(l!=np.roll(l,1,1))|(l!=np.roll(l,-1,1))
        early=age<4
        def avg(idx):return loss[idx].reshape(-1,6).mean(0)
        example=[]
        for i in [1,5,lengths[0],lengths[0]+5,np.where(early,-1,loss[:,:,0].mean(1)).argmax()]:
            example.append(dict(tick=i+1,x=z[i],target=z[i+1],pred=pred[i],rule=l[i],choice=names[slots[i]],previous=z[i-1]))
        row[tag]=dict(early=avg(early),late=avg(~early),full=avg(slice(None)),first=avg(slice(0,lengths[0])),accuracy=(names[slots[~early]]==l[~early]).mean(),examples=example)
        if n==48:
            row[tag].update(edge=avg(edge&~early[:,None]),inside=avg(~edge&~early[:,None]))
    a=row['large']['late'];b=row['small']['full']
    row.update(quality=a[0]<=1.5*a[3]+.002,advantage=a[0]<=min(.7*min(a[1],a[2],a[4]),.5*a[5]),agreement=row['large']['accuracy']>=.8,retained=b[0]<=1.2*b[1]+.002)
    row['passes']=all(row[k] for k in ['quality','advantage','agreement','retained'])
    return row
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(31400,31420)],default=lambda x:x.tolist(),allow_nan=False))
