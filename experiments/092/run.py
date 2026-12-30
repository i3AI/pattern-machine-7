from pathlib import Path
import numpy as np,json
N=32768;M=N+8192
def worlds(seed):
    rng=np.random.default_rng(seed)
    p=np.arange(12)
    T=.75*np.eye(12)+.25*(.8/3*((p[:,None]//4==p//4)&(p[:,None]!=p))+.05*((p[:,None]//4+1)%3==p//4))
    z=np.zeros(M+16,int);cdf=T.cumsum(1)
    for i,r in enumerate(rng.random(len(z)-1)):z[i+1]=np.searchsorted(cdf[z[i]],r)
    x=rng.permutation(48)[4*z+rng.integers(4,size=len(z))]
    change=np.r_[False,np.diff(z[:M]//4)!=0]
    yield 'travel',x[:M],x[16:],48,48,change,change,16
    a=rng.integers(8);b=rng.integers(4);h=u=v=0
    x=np.zeros(M+1,int);outer=np.zeros(M+1,bool);inner=outer.copy()
    for i,r in enumerate(rng.random(M+1)):
        outer[i]=h==a;inner[i]=outer[i] and u==b
        prob=(.9 if v.bit_count()%2 else .1) if inner[i] else .75 if outer[i] else .5
        k=x[i]=int(r<prob)
        if inner[i]:v=(2*v+k)%8
        if outer[i]:u=(2*u+k)%4
        h=(2*h+k)%8
    yield 'binary',x[:-1],x[1:],2,2,outer[:-1],inner[1:],1
    g=np.arange(M)%24==0;blue=np.zeros(M,bool)
    ix=np.flatnonzero(g)+rng.choice([4,6,8,10],g.sum());blue[ix[ix<M]]=True
    light=rng.integers(2,size=M)
    x=rng.permutation(6)[light+2*g+4*blue]
    for name in ['dot','control']:
        y=np.zeros(M,int)
        y[blue]=1+(light[g][:blue.sum()] if name=='dot' else rng.integers(2,size=blue.sum()))
        yield name,x,y,6,3,g,blue,1
def gate(x,ix,k,rng):
    n=min(4096,(ix<N).sum()//2);a=x[ix]
    c=np.full((k,k),.5);np.add.at(c,(a[:n-1],a[1:n]),1)
    p=c/c.sum(1,keepdims=True);s=-np.log2(p[a[:-1],a[1:]])
    tr=s[:n-1];v=np.sort(tr)[::-1][len(tr)//4]
    f=(len(tr)*.25-(tr>v).sum())/(tr==v).sum()
    return ix[1:][(s>v)|((s==v)&(rng.random(len(s))<f))],p
def evaluate(seed,x,y,k,l,critical,rare,delay):
    rng=np.random.default_rng(seed+3000)
    t=np.arange(M);a,p=gate(x,t,k,rng);b,q=gate(x,a,k,rng)
    test=t[N:];mask=rare[N:];ex=test[mask][:6]
    data=dict(inputs=[x[j-31:j+1].tolist() for j in ex],ticks=ex.tolist(),actual=y[ex].tolist(),models={})
    for j,(ix,prob) in enumerate([(t,p),(a,q)]):
        pos=np.searchsorted(ix,ex,side='right')-1
        data['stage'+str(j)]=dict(previous=x[ix[pos-1]].tolist(),observed=x[ix[pos]].tolist(),forecasts=prob[x[ix[pos-1]]].round(6).tolist(),at=ix[pos].tolist())
    for name,ix in dict(first=a,second=b,random4=t[rng.random(M)<.25],random16=t[rng.random(M)<.0625],stride4=t[::4],stride16=t[::16],every=t,now=[]).items():
        keep=np.zeros(M,bool);keep[ix]=True
        prev=np.r_[-1,np.maximum.accumulate(np.where(keep,t,-1))[:-1]]
        memory=np.where(prev<0,k,x[prev]);code=x*(k+1)+memory
        c=np.full((k*(k+1),l),1./l);np.add.at(c,(code[:N-delay],y[:N-delay]),1)
        r=c/c.sum(1,keepdims=True);pred=r[code[test]]
        loss=-np.log2(pred[np.arange(len(test)),y[test]])
        assert np.all(prev[test]<test)
        d=dict(loss=loss.mean(),rare=loss[mask].mean(),acc=(pred[mask].argmax(1)==y[test][mask]).mean(),
            rate=keep[N:].mean(),recall=keep[N:][critical[N:]].mean(),memory=memory[ex].tolist(),last=prev[ex].tolist(),outputs=r[code[ex]].round(6).tolist(),events=[keep[j-31:j+1].astype(int).tolist() for j in ex])
        if l==3:d['direction']=(pred[mask,1:].argmax(1)+1==y[test][mask]).mean()
        data['models'][name]=d
    return data
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([dict(seed=i,**{w:evaluate(i,*rest) for w,*rest in worlds(i)}) for i in range(1800,1820)]))
