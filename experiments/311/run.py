from pathlib import Path
import numpy as np,sys,json,runpy,copy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.stream_v1 import Stream
rules=runpy.run_path(str(here.parent/'308/run.py'))['rules']
def data(s,m):
    w=rules(np.random.default_rng(s))
    rng=np.random.default_rng([s,m])
    cycle=rng.permutation(4);successor=np.empty(4,int)
    successor[cycle]=np.roll(cycle,-1)
    seq=[0,1]*50+[2,3]*50+[0]
    while len(seq)<600:
        a=seq[-1];b=successor[a]
        others=[i for i in range(4) if i!=a and (m or i!=b)]
        seq.append(b if not m and rng.random()<.85 else rng.choice(others))
    lengths=rng.integers(20,53,600)
    event=np.repeat(np.arange(600),lengths)
    label=np.repeat(seq,lengths)
    x=rng.uniform(-1,1,(len(label),6))
    y=(x[:,None]@w[label])[:,0]+rng.normal(0,.03,x.shape)
    assert len(x)==lengths.sum() and (np.diff(seq)!=0).all()
    return x,y,label,event

def run():
    streams=[data(s,m) for s in range(31100,31120) for m in range(2)]
    n=len(streams);T=max(len(q[0]) for q in streams)
    x=np.zeros((T,n,6));y=x.copy();event=np.full((T,n),-1);label=np.zeros((T,n),int)
    for j,(a,b,c,d) in enumerate(streams):
        u=len(a);x[:u,j]=a;y[:u,j]=b;label[:u,j]=c;event[:u,j]=d
    starts=np.vstack((np.ones(n,bool),np.diff(event,axis=0)!=0))
    logs=[[] for _ in streams]
    net,mark=Stream(n),Stream(n)
    win=np.empty((T,n),int);size=win.copy();change=np.empty((T,n),bool)
    loss=np.empty((T,n,4));choice=np.empty((T,n,2),int)
    for t in range(T):
        f,p,_=net.predict(x[t]);g,h,_=mark.predict(x[t])
        pred=np.concatenate((f,g[:,:1]),1)
        loss[t]=((pred-y[t,:,None])**2).mean(-1)
        choice[t]=np.stack((p.argmax(1),h.argmax(1)),1)
        if t==8000:
            check=copy.deepcopy(net)
            assert np.array_equal(check.predict(x[t])[0],f)
            check.observe(x[t],-y[t])
            assert np.array_equal(net.predict(x[t])[0],f)
        for j in np.flatnonzero(((event[t]==400)|(event[t]==401)|(event[t]==500))&starts[t]):
            logs[j].append(dict(tick=t+1,event=event[t,j]+1,x=x[t,j],y=y[t,j],pred=pred[j],prob=p[j],marked=h[j],rule=label[t,j],previous=net.last[j],hazard=(net.count[j]+1)/(t+2)))
        change[t]=net.observe(x[t],y[t])
        mark.observe(x[t],y[t],label[t])
        win[t]=net.last;size[t]=net.size
    rows=[]
    for j,stream in enumerate(streams):
        if j%2==0:rows.append(dict(seed=31100+j//2))
        ev=event[:,j];truth=label[:,j];slot=win[:,j]
        end=ev>=400;first=end&starts[:,j];early=(ev>=200)&(ev<210)
        assert first.sum()==200
        names=np.full(9,-1)
        for i in range(8):
            idx=(ev>=0)&(ev<200)&(slot==i)
            if idx.any():names[i]=np.bincount(truth[idx]).argmax()
        correct=names[slot]==truth
        a=(names[choice[first,j,0]]==truth[first]).mean()
        b=(choice[first,j,1]==truth[first]).mean()
        hits=(first&change[:,j]).sum()
        mse=loss[end,j].mean(0);start=loss[first,j].mean(0)
        recog=correct[end].mean()>=.95 and correct[early].mean()>=.9
        future=a>=max(.7,.9*b)
        use=start[0]<=.98*min(start[1:3]) and mse[0]<=1.01*mse[2]
        rows[-1][['structured','independent'][j%2]]=dict(names=names[:8],examples=logs[j],first=start,all=mse,next=a,marked=b,accuracy=correct[end].mean(),early=correct[early].mean(),precision=hits/max(1,change[end,j].sum()),recall=hits/200,slots=size[len(stream[0])-1,j],recog=recog,future=future,use=use,passes=recog and future and use)
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
