from banks import *
from pm7.anchor_v1 import refresh,translate
from pm7.channel_v1 import means

def record(a,b,H,k,q):
    j,i=divmod(q,64);u,v,f=H[j]
    return dict(x=a[:,q*k],y=b[:,q*k],local=f[i,:,0],z=u[i],upper=v[i])

def run(seed):
    r=np.random.default_rng([seed,426])
    worlds=[world(seed+100000*j) for j in range(3)]
    d=np.column_stack([w[2] for w in worlds])
    x,y,_,_=probes(r,*d.T)
    _,history=encode(x,y,8)
    order=r.permutation(8)
    z=np.vstack([v[0] for v in history])[:,order]
    a,b=np.triu_indices(8,1);g=z[:,a]*z[:,b]
    raw=np.zeros_like(g);raw[7:]=means(g,8,np.arange(7,len(g)))
    screens=[];M=[]
    for f,*_ in worlds[:2]:
        u,v=f[:-1].transpose(1,0,2),f[1:].transpose(1,0,2)
        m,H=encode(u,v,1);screens.append((u,v,H));M.append(m)
    teacher=np.column_stack(M)
    c=r.normal(size=(len(g),2));t=c*d[:,:2]+r.normal(0,.05,c.shape)
    tr=slice(4096,6144)
    def design(q,m):return np.column_stack([q,q[:,None]*m])
    w=[fit(design(c[tr,j],M[j][tr]),t[tr,j]) for j in range(2)]
    blind=[fit(c[tr,j,None],t[tr,j]) for j in range(2)]
    prev=first=None;log=[];examples=[]
    for start in range(6144,16384,256):
        past=slice(start-2112,start-64);now=slice(start,start+256)
        models=refresh(g[past],raw[past],teacher[past],prev,first,r)
        prev=models[0]['v'];first=models[2]
        messages=[translate(raw[now],h) for h in models]+[teacher[now]]
        pred=[];inputs=[];weights=[]
        avg=raw[past].mean(0)
        for j in range(2):
            info=fit(design(c[past,j],raw[past]-avg),t[past,j])
            xx=[design(c[now,j],m[:,2*j:2*j+2]) for m in messages]+[c[now,j,None],design(c[now,j],raw[now]-avg)]
            ww=[w[j]]*7+[blind[j],info]
            pred.append(np.column_stack([row@v for row,v in zip(xx,ww)]))
            inputs.append([row[0] for row in xx]);weights.append(ww)
        pred=np.stack(pred,2);log.append(np.column_stack([t[now],pred.reshape(256,-1)]))
        if start in [6144,8192,10240,12288,14336,16128]:
            examples.append(dict(t=start,probe=record(x,y,history,8,start),motion=[record(*s,1,start) for s in screens],raw=raw[start],models=models,messages=[m[0] for m in messages],inputs=inputs,weights=weights,pred=pred[0],target=t[start]))
    l=np.vstack(log);err=(l[:,2:].reshape(-1,9,2)-l[:,None,:2])**2
    s=np.array([err[i:j].mean(0) for i,j in [(0,2048),(2048,6144),(6144,8192),(8192,10240)]])
    e=s[0];u=s[-1];total=u.sum(1)
    checks=np.column_stack([(s[:,:,0]<=.7*s[:,7:8,0]).T,u[:,0]<=1.5*e[:,0]+.03,u[:,1]<=.7*u[7,1],e[:,1]>=.85*e[7,1]])
    gates=checks.all(1)
    return dict(seed=seed,order=order,examples=examples,log=l,score=s,checks=checks,gates=gates,passes=bool(gates[0]),joint=bool(gates[4]),fixed=bool(gates[3]),beats=bool(total[0]<=.8*min(total[2],total[5])),basis=bool(total[0]<=.9*total[3]),viable=(u<=.7*u[7]).all(1))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(42600,42620)],default=lambda x:x.tolist(),allow_nan=False))
