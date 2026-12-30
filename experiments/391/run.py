from world import world,Hierarchy,np,json,Path
from pm7.downward_v1 import Downward
here=Path(__file__).resolve().parent
def run(seed):
    cmd,obs,_,_,amps=world(seed)
    rng=np.random.default_rng([seed,391]);v=rng.normal(size=4);v/=np.linalg.norm(v)
    a=rng.normal(size=len(amps));target=a*(amps@v)+rng.normal(0,.05,len(a))
    net=Hierarchy();reader=Downward();tail=np.zeros((129,20))
    log=[];examples=[]
    for b in range(128):
        sl=slice(b*512,(b+1)*512);i=slice(b*64,(b+1)*64)
        live,z,p,f=net.observe(cmd[:,sl],obs[:,sl])
        buf=np.vstack([tail,live]);tail=buf[-129:]
        if b<32:continue
        x=z[:,:4];actual=z[:,4:]
        h=buf[128:-1,:2];g=buf[128:-1,4:];wrong=buf[:64,:2]
        C=cmd[4:,sl].reshape(4,64,8,4).transpose(1,0,2,3)
        Y=obs[4:,sl].reshape(4,64,8).transpose(1,0,2)
        pred=reader.predict(x,h,g,wrong)
        messages=np.concatenate([pred,actual[:,None]],axis=1)
        sensory,device=reader.read(messages,C,a[i])
        if b>=96:
            err=((sensory-Y[:,None])**2).mean((2,3))
            ext=(device-target[i,None])**2
            log.append(np.stack([err,ext],1))
            if b in [96,105,115,127]:
                for k in [0,int(err[:,0].argmax()),int(ext[:,0].argmax())]:
                    examples.append(dict(b=b,k=k,x=x[k],h=h[k],wrong=wrong[k],g=g[k],msg=messages[k],cmd=C[k],truth=Y[k],pred=sensory[k],action=a[i][k],target=target[i][k],device=device[k],local=f[k],inputs=cmd[:,sl][:,8*k:8*k+8],readings=obs[:,sl][:,8*k:8*k+8,0],upper=p[k]))
        reader.learn(x,h,g,actual,C,Y,a[i],target[i] if 80<=b<96 else None)
    log=np.vstack(log);s=log.mean(0)
    gates=np.column_stack([s[:,0,None]<=.85*s[:,2:5],s[:,0]<=1.25*s[:,1]+.01])
    assert reader.device.n==1024
    return dict(seed=seed,score=s,gates=gates,passes=bool(gates.all()),beats=bool(np.all(s[:,0]<=.9*s[:,1])),log=log,examples=examples)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(39100,39120)],default=lambda x:x.tolist(),allow_nan=False))
