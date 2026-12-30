from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.paired_v1 import Paired
from pm7.phase_v1 import fit
from pm7.conditional_v1 import bind

def world(seed):
    n=32768
    g=np.random.default_rng(seed)
    switch=g.random(n)<1/128
    d=(-1)**(seed%2+switch.cumsum())
    age=np.arange(n)-np.maximum.accumulate(np.where(switch,np.arange(n),0))
    a=g.uniform(0,2*np.pi,3)+(d[:,None]*[.9,-1.2,.65]+g.normal(0,.55,(n,3))).cumsum(0)
    a=np.stack([np.cos(a),np.sin(a)],2).reshape(n,6)
    b=g.normal(size=(n,3,2))
    w=np.exp(1j*np.array([.65,1.1,-.9]))
    bg=g.normal(size=(n,4))
    for i in range(1,n):
        z=(b[i-1,:,0]+1j*b[i-1,:,1])*(w if d[i]>0 else w.conj())
        b[i]=.9*np.stack([z.real,z.imag],1)+np.sqrt(.19)*b[i]
        bg[i]=.95*bg[i-1]+np.sqrt(1-.95**2)*bg[i]
    def mix():
        return np.linalg.qr(g.normal(size=(8,8)))[0],g.normal(0,.025,(n,8))
    ma,na=mix();mb,nb=mix()
    x=np.column_stack([a,bg[:,:2]])@ma+na
    partners=[np.column_stack([b.reshape(n,6),v])@mb+nb for v in [bg[:,2:],bg[:,:2]]]
    rng=np.random.default_rng([seed,350])
    u=rng.uniform(0,2*np.pi,n)
    c=np.stack([np.cos(u),np.sin(u)],1)
    return x,partners,c,c*d[:,None]+rng.normal(0,.05,c.shape),d,age,bg[:,:2]

def evaluate(x,y,c,meter,d,age,bg):
    a,b=[z[:16384].reshape(-1,16) for z in (x,y)]
    models=[Paired(a,b),Paired(a[:-1],a[1:]),Paired(a,np.roll(b,4096,0)),Paired(a[:,8:],b[:,8:])]
    t=np.r_[16400:17424,17440:32767]
    assert t[1023]+7<t[1024] and t[0]-15>=16384
    ix=t[:,None]+np.arange(-15,1)
    pairs=np.column_stack([x[:-1],x[1:]])
    codes=[model.read(pairs if j<3 else x[1:])[ix[:,::2]].mean(1) for j,model in enumerate(models)]
    r=x[ix]
    assert np.array_equal(pairs[ix[0,::2]],r[0].reshape(8,16))
    m=r[:,:-1].transpose(0,2,1)@r[:,1:]/15
    i,j=np.triu_indices(8,1)
    codes.extend([(m[:,i,j]-m[:,j,i])/2,d[t,None]])
    test=t[1024:]
    def predict(z,v):return z[1024:]@fit(z[:1024],v[t[:1024]])
    P=np.stack([predict(bind(c[t],z),meter) for z in codes],1)
    info=np.stack([predict(np.column_stack([z,np.ones(len(t))]),np.column_stack([d,bg])) for z in codes],1)
    r2=1-((info[:,:,1:]-bg[test,None])**2).sum((0,2))/((bg[test]-bg[test].mean(0))**2).sum()
    acc=np.sign(info[:,:,0])==d[test,None]
    loss=((P-meter[test,None])**2).sum(2)
    group=np.searchsorted([16,64],age[test],side='right')
    scores=[];counts=[];accuracy=[];examples=[]
    for h in range(3):
        rows=np.flatnonzero(group==h)
        scores.append(loss[rows].mean(0));counts.append(len(rows));accuracy.append(acc[rows].mean(0))
        for k in [rows[0],rows[loss[rows,0].argmax()],rows[(loss[rows,1]-loss[rows,0]).argmax()]]:
            u=test[k]
            examples.append(dict(t=u,history=x[u-15:u+1],state=c[u],ctx=[z[k+1024] for z in codes],age=age[u],pred=P[k],truth=meter[u],loss=loss[k],probe=info[k],background=bg[u]))
    total=loss.mean(0)
    s=scores[-1]
    gates=[accuracy[-1][0]>=.9,s[0]<=.25,*list(s[0]<=.5*s[1:4]),total[0]<=1.25*total[4]+.02]
    return dict(counts=counts,score=scores,accuracy=accuracy,r2=r2,examples=examples,total=total,gates=gates,passes=bool(all(gates)))
def run(seed):
    x,partners,*rest=world(seed)
    a,b=[evaluate(x,y,*rest) for y in partners]
    assert np.allclose(np.array(a['total'])[[1,4,5]],np.array(b['total'])[[1,4,5]])
    return dict(seed=seed,conditions=[a,b],clean=a['passes'],shared=b['passes'])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(35000,35020)],default=lambda x:x.tolist(),allow_nan=False))
