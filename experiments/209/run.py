from pathlib import Path
import numpy as np,json,runpy,math
here=Path(__file__).resolve().parent
b=runpy.run_path(str(here.parent/'207/run.py'));a=b['a'];W=b['W']
class Unit:
    def __init__(self):
        self.E=[0.]*216;self.t=[1.]*13824;self.p=[.5]*13824;self.reset()
    def reset(self):self.hist=[];self.bits=0
    def step(self,s,u,y):
        self.hist=[s]+self.hist[:5];self.bits=(self.bits*2+u)&63
        r=[(0.,.5,.5)];top=0.
        for h,z in enumerate(self.hist):
            i=h*36+z;k=i*64+(self.bits&((2<<h)-2))
            v=self.E[i];top=max(top,v);l=self.p[k]/self.t[k];d=self.p[k+1]/self.t[k+1]
            r.append((v,l,d));p=d if u else l
            self.E[i]+=math.log(2*(p if y else 1-p));self.t[k+u]+=1;self.p[k+u]+=y
        a0=a1=w=0.
        for v,l,d in r:
            q=math.exp(v-top);w+=q;a0+=q*l;a1+=q*d
        return a0/w,a1/w
def gated(mode,offset,emit,guess,aux,u,Y,target):
    n=len(u);ix=np.arange(n);pred=np.full((n,2),.5);units=[Unit() for k in range(4)]
    was=set();updates=0;route=np.full(n,-1);chosen=0
    boundaries=np.unique(np.r_[0,n,np.where((ix+offset)%2048==0)[0],np.where((ix+offset)%2048==512)[0],W,2*W])
    score=np.zeros(4)
    for l,h in zip(boundaries,boundaries[1:]):
        pos=(l+offset)%2048;block=(l+offset)//2048
        if not pos:score.fill(0)
        if mode=='known':active=[int(target[l])]
        elif pos<512:active=list(range(4))
        else:active=[block%4 if mode=='cycle' else chosen]
        if len(active)==1:route[l:h]=active[0]
        pred[l:h]=0
        for k in active:
            if k not in was:units[k].reset()
            z=k//2;F=np.full((h-l,2),.5)
            for j in np.flatnonzero(emit[z,l:h])+l:
                m=guess[z,j];q=units[k].step(int(aux[k%2][j]),int(m[u[j]]),int(Y[j]))
                F[j-l]=q[m[0]],q[m[1]];updates+=1
            pred[l:h]+=F/len(active)
            if len(active)>1:
                p=F[ix[l:h]-l,u[l:h]];score[k]+=np.log(np.where(Y[l:h],p,1-p)).sum()
        if len(active)>1:chosen=int(score.argmax())
        was=set(active)
    return pred,updates,route
def trigger(mode,offset,emit,guess,aux,u,Y,target):
    n=len(u);ix=np.arange(n);pred=np.zeros((n,2));units=[Unit() for _ in range(4)]
    was=set();updates=0;route=np.full(n,-1);chosen=-1;recent=[];l=0
    while l<n:
        explore=chosen<0;h=min(n,l+(512 if explore else 128))
        active=list(range(4)) if explore else [chosen]
        route[l:h]=chosen;score=[]
        for k in active:
            if k not in was:units[k].reset()
            z=k//2;F=np.full((h-l,2),.5)
            for j in np.flatnonzero(emit[z,l:h])+l:
                m=guess[z,j];q=units[k].step(int(aux[k%2][j]),int(m[u[j]]),int(Y[j]))
                F[j-l]=q[m[0]],q[m[1]];updates+=1
            pred[l:h]+=F/len(active)
            p=F[ix[l:h]-l,u[l:h]];score.append(np.log(2*np.where(Y[l:h],p,1-p)).sum())
        if explore:
            if max(score)>5:chosen=int(np.argmax(score))
            recent=[]
        else:
            recent=(recent+score)[-2:]
            if sum(recent)<=0:chosen=-1
        was=set(active);l=h
    return pred,updates,route
def run(seed):
    r=np.random.default_rng(seed);n=3*W;u=r.integers(2,size=n);ix=np.arange(n)
    lower,displays,Y,pref=zip(b['channel'](r,u),b['channel'](r,u));p,q=r.integers(2,size=2)
    lower=lower[::1-2*p];displays=displays[::1-2*q]
    source=ix//W%2;target=2*(p^source)+(q^source)
    Y=np.array(Y)[source,ix];pref=np.array(pref)[source,ix]
    low=[];emit=[]
    for s,y in lower:
        f,e,_=a['unit'](s,u,y);low.append(f);emit.append(e>5)
    low=np.array(low);emit=np.array(emit);guess=(low>.5).astype(int);F=np.full((4,n,2),.5)
    for k in range(4):
        z=k//2;mask=emit[z];v=guess[z,ix,u]
        pred,_,_=a['unit'](displays[k%2][mask],v[mask],Y[mask])
        F[k,mask]=np.take_along_axis(pred,guess[z,mask],axis=1)
    E=a['evidence'](F,u,Y);B=E.copy();B[:,512:]-=E[:,:-512];choice=B.argmax(0)
    windows=[(j*W+i,j*W+v) for j in range(3) for i,v in [(0,4096),(W-8192,W)]]
    t=np.array([np.where(pref[i:j]>=0)[0][0]+i for i,j in windows]);offset=r.integers(2048)
    out=dict(seed=seed,events=t,target=target[t],models={},ticks=n,offset=offset,preferred=pref[t],observed=Y[t],buttons=u[t],emitted=emit[:,t].T,low=low[:,t].transpose(1,0,2),aux=np.stack(displays,1)[t],symbols=np.stack([x for x,y in lower],1)[t])
    for k in ['all','scheduled','trigger']:
        pred,num,route=(F[choice,ix],2*emit.sum(),choice) if k=='all' else (trigger if k=="trigger" else gated)(k,offset,emit,guess,displays,u,Y,target)
        prob=pred[ix,u];loss=-np.log(np.where(Y,prob,1-prob));ok=pred.argmax(1)==pref
        M=dict(q=pred[t],loss=loss.mean(),updates=num,route=route[t],windows=[])
        for i,j in windows:
            v=slice(i,j);M['windows'].append(dict(success=.1+.8*ok[v][pref[v]>=0].mean(),loss=loss[v].mean()))
        out['models'][k]=M
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(11100,11120)],default=lambda x:x.tolist(),allow_nan=False))
