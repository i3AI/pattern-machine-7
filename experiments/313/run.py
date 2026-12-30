from pathlib import Path
import numpy as np,sys,json,copy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.stream_v1 import Stream
from pm7.bank_v1 import ridge

def data(s,m):
    E=np.eye(6)
    w=np.linalg.qr(np.random.default_rng([s,313,1]).normal(size=(4,6,6)))[0] if m else np.stack([np.roll(E,1,1),np.roll(E,-1,1),E,-E])
    rng=np.random.default_rng([s,313,0])
    seq=[0,1]*50+[2,3]*50+[0,1]*25+[2]
    while len(seq)<450:
        seq.append((seq[-1]+(1 if rng.random()<.85 else rng.integers(2,4)))%4)
    event=np.repeat(np.arange(450),rng.integers(20,53,450))
    label=np.array(seq)[event]
    noise=rng.normal(0,.5*np.sqrt(1-.98**2),(len(label),6))
    z=np.empty((len(label)+1,6));z[0]=rng.normal(0,.5,6)
    for i,a in enumerate(label):z[i+1]=.98*z[i]@w[a]+noise[i]
    assert np.allclose(z[1:]-.98*(z[:-1,None]@w[label])[:,0],noise)
    return z[:-1],z[1:],label,event,noise

def run():
    streams=[data(s,m) for s in range(31300,31320) for m in range(2)]
    n=len(streams);T=max(len(q[0]) for q in streams)
    x=np.zeros((T,n,6));y=x.copy();event=np.full((T,n),-1);label=np.zeros((T,n),int)
    for j,(a,b,c,d,noise) in enumerate(streams):
        assert np.array_equal(a[1:],b[:-1]) and np.array_equal(noise,streams[j-j%2][4])
        u=len(a);x[:u,j]=a;y[:u,j]=b;label[:u,j]=c;event[:u,j]=d
    starts=np.vstack((np.ones(n,bool),np.diff(event,axis=0)!=0))
    logs=[[] for _ in streams]
    net,mark=Stream(n),Stream(n)
    inv=np.tile(np.eye(6)/.05,(n,1,1));weights=np.zeros_like(inv)
    win=np.empty((T,n),int);size=win.copy();change=np.empty((T,n),bool)
    loss=np.empty((T,n,6));choice=np.empty((T,n,2),int)
    for t in range(T):
        f,p,_=net.predict(x[t]);g,h,_=mark.predict(x[t])
        pooled=x[t,:,None]@weights
        pred=np.concatenate((f,g[:,:1],pooled,x[t,:,None]),1)
        loss[t]=((pred-y[t,:,None])**2).mean(-1)
        choice[t]=np.stack((p.argmax(1),h.argmax(1)),1)
        if t in (120,8000):
            check=copy.deepcopy(net)
            check.observe(x[t],-y[t])
            assert np.array_equal(net.predict(x[t])[0],f)
            assert np.allclose(weights[0],ridge(x[:t,0],y[:t,0]))
        for j in np.flatnonzero(np.isin(event[t],[50,150,200,350])&(starts[t]|starts[t-1])):
            logs[j].append(dict(tick=t+1,event=event[t,j]+1,x=x[t,j],y=y[t,j],pred=pred[j],prob=p[j],rule=label[t,j],previous=net.last[j]))
        change[t]=net.observe(x[t],y[t])
        mark.observe(x[t],y[t],label[t])
        win[t]=net.last;size[t]=net.size
        v=inv@x[t,:,:,None]
        gain=v/(1+x[t,:,None]@v)
        weights+=gain@(y[t,:,None]-pooled)
        inv-=gain@v.transpose(0,2,1)
    rows=[]
    for j,stream in enumerate(streams):
        if j%2==0:rows.append(dict(seed=31300+j//2))
        ev=event[:,j];truth=label[:,j];slot=win[:,j]
        end=ev>=350;first=end&starts[:,j];early=(ev>=200)&(ev<210)
        assert first.sum()==100 and len(logs[j])==8
        names=np.full(9,-1)
        counts=np.zeros((8,4),int)
        for i in range(8):
            idx=(ev>=0)&(ev<200)&(slot==i)
            counts[i]=np.bincount(truth[idx],minlength=4)
            if idx.any():names[i]=counts[i].argmax()
        correct=names[slot]==truth
        hit=(first&change[:,j]).sum()
        mse=np.stack([loss[mask,j].mean(0) for mask in [(ev>=50)&(ev<100),(ev>=150)&(ev<200),early,end]])
        start=loss[first,j].mean(0)
        recog=correct[end].mean()>=.9 and correct[early].mean()>=.9
        preserve=(mse[:,0]<=1.2*mse[:,3]+.002).all()
        gain=(mse[:,0]<=.7*mse[:,4:].min(1)).all()
        rows[-1][['ring','mixed'][j%2]]=dict(counts=counts,examples=logs[j],first=start,mse=mse,next=(names[choice[first,j,0]]==truth[first]).mean(),marked=(choice[first,j,1]==truth[first]).mean(),accuracy=correct[end].mean(),early=correct[early].mean(),precision=hit/max(1,change[end,j].sum()),recall=hit/100,slots=size[len(stream[0])-1,j],recog=recog,preserve=preserve,gain=gain,passes=recog and preserve and gain,feedback=start[0]<=.98*start[1],control=(mse[:,3]<=.7*mse[:,4]).all())
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
