from world import world,Hierarchy,np,json,Path
from pm7.downward_v1 import Downward
here=Path(__file__).resolve().parent
def run(seed):
    cmd,obs,_,_,amps=world(seed)
    rng=np.random.default_rng([seed,391]);v=rng.normal(size=4);v/=np.linalg.norm(v)
    a=rng.normal(size=len(amps));target=a*(amps@v)+rng.normal(0,.05,len(a))
    net=Hierarchy();reader=Downward();tail=np.zeros((129,20))
    from pm7.precision_v1 import Precision
    from pm7.loop_v1 import rollout
    path=Precision();last=np.zeros((8,2))
    gen=np.random.default_rng([seed,392])
    logs=[];examples=[]
    for b in range(128):
        sl=slice(b*512,(b+1)*512);i=slice(b*64,(b+1)*64)
        projection=net.upper.aligned.copy()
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
        codes,gain,noise,var=path.infer(pred[:,0],base,slope,seen)
        if b>=96:
            corrected,priors,context=rollout(x,p,projection,last,reader.maps[0].w,codes[:,2],gain)
            assert np.allclose(corrected[0],codes[0,0])
            messages=np.concatenate([corrected,codes[:,[2,0]]],1)
            sensory,device=reader.read(messages,C,a[i])
            err=((sensory[:,:,:,3:]-Y[:,None,:,3:])**2).mean((2,3))
            ext=(device-target[i,None])**2
            logs.append(np.stack([err,ext],1))
            if b in [96,105,115,127]:
                for k in [0,16,63,int(err[:,0].argmax()),int(ext[:,0].argmax())]:
                    examples.append(dict(b=b,k=k,x=x[k],h=h[k],context=context[k],priors=priors[k],msg=messages[k],cmd=C[k],truth=Y[k],pred=sensory[k],action=a[i][k],target=target[i][k],device=device[k],local=f[k],inputs=cmd[:,sl][:,8*k:8*k+8],readings=obs[:,sl][:,8*k:8*k+8,0],upper=p[k],seen=seen[k],gain=gain[k],noise=noise[k],var=var))
        last=((x[-8:,:,None]*(actual[-8:]-p[-8:])[:,None,:]).reshape(8,16)@projection)
        path.update(codes,base,slope,Y)
        reader.learn(x,h,g,actual,C,Y,a[i],target[i] if 80<=b<96 else None)
    logs=np.array(logs)
    scores=np.array([logs[:,t].mean((0,1)) for t in [slice(0,8),slice(32,None),slice(None)]])
    s=scores[1]
    gates=np.column_stack([s[:,0,None]<=.9*s[:,3:5],s[:,0]<=1.25*s[:,5]+.01,s[:,0]<s[:,1]])
    return dict(seed=seed,score=scores,gates=gates,passes=bool(gates.all()),beats=bool(np.all(s[:,0]<=.9*s[:,2])),log=logs,examples=examples)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(39300,39320)],default=lambda x:x.tolist(),allow_nan=False))
