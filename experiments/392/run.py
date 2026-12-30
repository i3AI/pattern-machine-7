from world import world,Hierarchy,np,json,Path
from pm7.downward_v1 import Downward
here=Path(__file__).resolve().parent
def run(seed):
    cmd,obs,_,_,amps=world(seed)
    rng=np.random.default_rng([seed,391]);v=rng.normal(size=4);v/=np.linalg.norm(v)
    a=rng.normal(size=len(amps));target=a*(amps@v)+rng.normal(0,.05,len(a))
    net=Hierarchy();reader=Downward();tail=np.zeros((129,20))
    from pm7.precision_v1 import Precision
    paths=[Precision(),Precision()]
    gen=np.random.default_rng([seed,392])
    logs=[[],[]];examples=[[],[]]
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
        base=np.stack([C[:,j]@m.w[:4,0] for j,m in enumerate(reader.decoders)],1)
        slope=np.stack([C[:,j]@m.w[4:,0] for j,m in enumerate(reader.decoders)],1)
        noisy=gen.integers(2,size=(64,4))
        seen=Y[:,:,:3]+gen.normal(size=(64,4,3))*np.where(noisy,3,.05)[:,:,None]
        shock=(gen.random(64)<.25)&(b>=96)
        for j,path in enumerate(paths):
            prior=np.where((shock & bool(j))[:,None],pred[:,4],pred[:,0])
            codes,gain,noise,var=path.infer(prior,base,slope,seen)
            messages=np.concatenate([codes,actual[:,None]],axis=1)
            sensory,device=reader.read(messages,C,a[i])
            if b>=96:
                err=((sensory[:,:,:,3:]-Y[:,None,:,3:])**2).mean(3)
                ext=(device-target[i,None])**2
                logs[j].append(np.column_stack([shock,noisy,gain,err.mean(2),ext]))
                if b in [96,105,115,127]:
                    for k in [0,int(np.argmax(shock)),int(err[:,0].mean(1).argmax()),int(ext[:,0].argmax())]:
                        examples[j].append(dict(b=b,k=k,shock=bool(shock[k] and j),x=x[k],h=h[k],wrong=wrong[k],msg=messages[k],cmd=C[k],truth=Y[k],pred=sensory[k],action=a[i][k],target=target[i][k],device=device[k],local=f[k],inputs=cmd[:,sl][:,8*k:8*k+8],readings=obs[:,sl][:,8*k:8*k+8,0],upper=p[k],seen=seen[k],gain=gain[k],noise=noise[k],var=var,slope=slope[k],base=base[k]))
            path.update(codes,base,slope,Y)
        reader.learn(x,h,g,actual,C,Y,a[i],target[i] if 80<=b<96 else None)
    logs=np.array([np.vstack(t) for t in logs])
    errors=logs[:,:,9:].reshape(2,2048,2,6)
    s=errors.mean(1);bad=errors[1,logs[1,:,0]>0].mean(0)
    gates=[bool(np.all(s[:,:,0]<=.9*s[:,:,k])) for k in [1,2]]+[bool(np.all(s[:,:,0]<=1.10*s[:,:,4]+.01)),bool(bad[0,0]<=1.1*bad[0,2]+.01)]
    return dict(seed=seed,score=s,bad=bad,gates=gates,passes=bool(all(gates)),beats=bool(np.all(s[:,:,0]<=.9*s[:,:,3])),log=logs,examples=examples)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(39200,39220)],default=lambda x:x.tolist(),allow_nan=False))
