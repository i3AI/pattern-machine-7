from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r695.unit import Net,Panel
import copy,base64,zlib
def streams(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    r=np.random.default_rng([695,k])
    img=pix[k,r.permutation(3072)].reshape(192,16,14,14).transpose(0,2,1,3).reshape(2688,16,14)/127.5-1
    img=np.where(img>0,1.,-1.)
    img*=np.repeat(np.random.default_rng([695,k,4]).choice([-1,1],(192,16,1)),14,axis=0)
    src=r.permutation([0,1]*7);sign=r.choice([-1,1],14)
    s=r.choice([-1,1],(2688,16,2));mask=r.random(s.shape)<[.04,.22];mask[0]=True
    z=s[np.maximum.accumulate(mask*np.arange(2688)[:,None,None],0),np.arange(16)[:,None],np.arange(2)]
    sig=z[:,:,src]*sign*np.where(r.random(img.shape)<.9,1,-1)
    def observe(v):
        x=np.argsort(r.random(v.shape),axis=2)[:,:,:2]
        h=r.integers(2,size=x.shape)
        clean=np.take_along_axis(v,x,axis=2)
        y=clean+np.where(h,1,.1)*r.normal(size=x.shape)
        return v,x,h,clean,y
    G=np.random.default_rng([695,k,3]).normal(size=(32,14));G/=np.linalg.norm(G,axis=1,keepdims=True)
    r=np.random.default_rng([695,k,2])
    groups=r.permutation(16).reshape(4,4)
    ids=np.argsort(groups.ravel())//4
    pairs=np.vstack([groups[:,:2],np.stack([groups[:,2],np.roll(groups[:,3],1)],1)])
    mate=np.empty(16,int);mate[pairs]=pairs[:,::-1]
    config=r.integers(2,size=(192,4));config[:,3]=(config[:,:3].sum(1)+(np.arange(192)>=160))%2
    D=np.repeat(config[:,ids],14,axis=0)
    return observe(np.where(D[:,:,None],img,sig)),G,D,mate,ids,config
def inputs(k):
    (V,X,H,C,Y),G,D,mate,ids,config=streams(k)
    r=np.random.default_rng([695,k,6]);perm=r.permutation(14);s=r.choice([-1,1],14)
    Z=V[:,:,perm]*s;U=np.argsort(perm)[X];T=C*s[U];W=Y*s[U]
    ix=np.where(ids==ids[mate])[0]
    r=np.random.default_rng([695,k,8]);bad=np.zeros(16,bool)
    for j in range(4):bad[r.choice(ix[ids[ix]==j])]=True
    wrong=np.array([r.choice(np.where(ids!=v)[0]) for v in ids[ix]])
    return (V,X,H,C,Y),(Z,U,H,T,W),G,D,mate,ix,bad[ix],wrong
def run(k):
    old,new,G,D,mate,ix,bad,wrong=inputs(k)
    V,X,H,C,Y=old;Z,U,_,T,W=new
    net=Net(k,mate);panel=Panel(k);control=Panel(k)
    scores=[];cases=[];worst=-1;tr=[]
    for t in range(160*14):
        if t==96*14:checkpoint=net.maps[0].copy()
        if t%14==8:
            p=2*net.q[0]-1
            if t>=96*14:
                m=mate[ix];w=(net.V[ix]*net.V[m]).sum(1)
                a=net.profile[ix]*net.links[m];b=net.profile[m]*net.links[ix]
                dense=(a*b).sum(1)/np.maximum(1e-10,np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
                donor=np.where(bad,p[wrong],p[m])
                panel.start=(1+np.stack([w*donor,w*0,w*p[wrong],dense*donor,w*donor,2*D[t,ix]-1,w*p[m]]))/2
                q=panel.start.copy()
                for j in range(t,t+4):
                    q=panel.update(q,U[j,ix],T[j,ix],True)
                    if j==t:tr.append(dict(start=panel.start,post=q.copy(),w=w,donor=donor,t=t))
            net.upper(p)
        net.issue(X[t],Y[t],H[t],D[t]);net.learn(X[t],Y[t],H[t],C[t],D[t],True)
    control.maps=np.stack([checkpoint,net.maps[0]])
    for t in range(160*14+8,192*14,14):
        R=(net.s/net.n)[H[t,ix]]
        ep=[]
        for model,(v,x,h,c,y) in [(panel,new),(control,old)]:
            z,q=model.test(x[t-8:t+1,ix],c[t-8:t+1,ix],y[t,ix],R)
            missing=(z-v[t,ix])**2;missing[:,np.arange(8)[:,None],x[t,ix]]=0
            future=(.8*z-v[t+1,ix])**2
            truth=v[t+1,ix]@G.T;action=np.where(z@G.T>=0,1,-1)
            regret=abs(truth)-action*truth
            L=np.stack([missing.sum(2)/12,future.mean(2),regret.mean(2)],2).transpose(1,2,0)
            ep.append(L)
            if model is panel:
                def sample(i,j):
                    l=ix[i]
                    return dict(t=t,i=int(i),j=int(j),x=x[t,l],h=h[t,l],y=y[t,l],actual=v[t,l],next=v[t+1,l],p=z[:,i],f=.8*z[:,i],use=q[:,i],goal=G[j],action=action[:,i,j],loss=regret[:,i,j],R=R[i],history=c[t-8:t,l],channels=x[t-8:t,l])
                if not cases:
                    for flag in [False,True]:cases.append(sample(np.where(bad==flag)[0][0],0))
                if L[:,0,0].max()>worst:badcase=sample(L[:,0,0].argmax(),0);worst=L[:,0,0].max()
            elif t==160*14+8:
                orig=dict(p=z[:,0],use=q[:,0],x=x[t,ix[0]],y=y[t,ix[0]],actual=v[t,ix[0]])
        scores.append(np.concatenate(ep,2))
    scores=np.stack(scores);cost=np.vstack([scores[:,mask].mean((0,1)) for mask in [np.ones(8,bool),~bad,bad]])
    return dict(k=k,data=cases+[badcase],cost=cost,win=cost[:,0]<cost[:,1],maps=panel.maps,old=control.maps,tr=tr,bad=bad,orig=orig),scores
def stats(rows):
    idx=np.random.default_rng([695,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

