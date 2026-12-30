from probes import world,Hierarchy,np,json,Path
from motion import world as rotating,Unit
from pm7.residual_feedback_v1 import Feedback,Readout
here=Path(__file__).resolve().parent

def streams(seed,vision,mask=False):
    if vision:
        frames,vel,_,cmd,_=rotating(seed)
        if mask:frames[12289:,4:]+=5
        rng=np.random.default_rng([seed,395]);v=rng.normal(size=4);v/=np.linalg.norm(v)
        target=cmd*(vel[:,4:]@v)+rng.normal(0,.05,len(cmd))
        lower=[Unit(2,2,1) for _ in range(8)];upper=Unit(4,4,1)
        tail=np.zeros((7,1))
        for b in range(256):
            i=slice(b*64,b*64+64)
            prev,now=frames[:-1][i],frames[1:][i]
            parts=[u.observe(prev[:,j],now[:,j]) for j,u in enumerate(lower)]
            z=np.column_stack([r[0] for r in parts])
            m,_,_,p=upper.observe(z[:,:4],z[:,4:])
            g=np.vstack([tail,m]);tail=g[-7:]
            ctx=np.lib.stride_tricks.sliding_window_view(g,8,axis=0).mean(-1)
            yield z,ctx,p,cmd[i],target[i],prev[:,:,None,:],now[:,:,None,:],np.stack([r[3] for r in parts],1)[:,:,None,:]
    else:
        u,y,_,_,amps=world(seed)
        if mask:y[4:,96*512:]+=5
        rng=np.random.default_rng([seed,391]);v=rng.normal(size=4);v/=np.linalg.norm(v)
        cmd=rng.normal(size=len(amps));target=cmd*(amps@v)+rng.normal(0,.05,len(cmd))
        net=Hierarchy()
        for b in range(128):
            i=slice(b*64,b*64+64);j=slice(b*512,b*512+512)
            live,z,p,f=net.observe(u[:,j],y[:,j])
            yield z,live[:,:2],p,cmd[i],target[i],u[:,j].reshape(8,64,8,4).transpose(1,0,2,3),y[:,j].reshape(8,64,8,1).transpose(1,0,2,3),f[:,:,:,None]

def evaluate(seed,vision,mask=False):
    first,last=(128,160) if vision else (80,96)
    log=[];examples=[]
    for b,(z,ctx,p,a,target,C,Y,f) in enumerate(streams(seed,vision,mask)):
        if not b:
            feedback=Feedback(ctx.shape[1]);tail=np.zeros((129,ctx.shape[1]))
            reader=Readout(C.shape[-1],Y.shape[-1])
        g=np.vstack([tail,ctx]);tail=g[-129:]
        h,old=g[128:-1],g[:64]
        msgs,l=feedback.step(z[:,:4],z[:,4:],h,old,b>=32)
        pred,device=reader.step(msgs,C[:,4:],Y[:,4:],a,target,b>=32,first<=b<last)
        if b<last:continue
        err=((pred-Y[:,None,4:])**2).mean((2,3,4))
        ext=(device-target[:,None])**2
        log.append(np.stack([err,ext],1))
        if b in ([160,191,192,220,255] if vision else [96,105,115,127]):
            for k in [0,int(err[:,0].argmax()),int(ext[:,0].argmax())]:
                examples.append(dict(b=b,k=k,z=z[k],h=h[k],old=old[k],history=l[k],upper=p[k],messages=msgs[k],inputs=C[k],outputs=Y[k],local=f[k],pred=pred[k],device=device[k],cmd=a[k],target=target[k]))
    log=np.vstack(log)
    s=log[-(4096 if vision else 2048):].mean(0)
    gates=np.column_stack([s[:,0,None]<=.9*s[:,[1,4,5]],s[:,0]<=1.1*s[:,3]+.001])
    return dict(log=log,examples=examples,score=s,familiar=log[:2048].mean(0) if vision else None,gates=gates,
        passes=bool(gates.all()),beats=bool(np.all(s[:,0]<=.90*s[:,3])),joint=bool(np.all(s[:,3,None]<=.9*s[:,[1,5]])))
def run(seed):
    rows=[evaluate(seed,v) for v in [False,True]]
    return dict(seed=seed,rows=rows,**{k:all(t[k] for t in rows) for k in ['passes','beats','joint']})
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(39600,39620)],default=lambda x:x.tolist(),allow_nan=False))
