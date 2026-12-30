from world import world,np,json,Path
from pm7.downward_v2 import Downward
from pm7.partial_v1 import Partial,Calibration
here=Path(__file__).resolve().parent

class Pathway:
    def __init__(self):
        self.net=Partial();self.reader=Downward();self.cal=Calibration()
        self.prev=np.zeros(20)
    def step(self,sources,C,Y,seen,a,target):
        n=Y.shape[2]
        available=C[:,:,:n]
        live,z,p,f=self.net.observe_available([*sources[0],*available.transpose(1,0,2,3)],[*sources[1],*Y.transpose(1,0,2)])
        past=np.vstack([self.prev,live[:-1]]);self.prev=live[-1]
        h=past[:,:2];g=past[:,4:]
        x=z[:,:4];actual=z[:,4:]
        prior=self.reader.predict(x,h,g,h)[:,0]
        base=np.stack([C[:,j]@m.w[:4,0] for j,m in enumerate(self.reader.decoders)],1)
        slope=np.stack([C[:,j]@m.w[4:,0] for j,m in enumerate(self.reader.decoders)],1)
        codes,gain,_,_=self.cal.infer(prior,base,slope,seen)
        sensory,device=self.reader.read(codes,C,a)
        if self.net.upper.n>32*64:
            self.cal.update(codes,base[:,:,:n],slope[:,:,:n],Y)
            self.reader.learn(x,h,g,actual,available,Y,a,target)
        return sensory,device,codes,gain,actual,x,h,p,f

def run(seed,mask=False):
    cmd,obs,_,_,amps=world(seed)
    rng=np.random.default_rng([seed,391]);v=rng.normal(size=4);v/=np.linalg.norm(v)
    a=rng.normal(size=len(amps));target=a*(amps@v)+rng.normal(0,.05,len(a))
    gen=np.random.default_rng([seed,392]);paths=[Pathway(),Pathway()]
    log=[];examples=[];signals=[]
    for b in range(128):
        sl=slice(b*512,b*512+512);i=slice(b*64,b*64+64)
        U=cmd[:,sl].reshape(8,64,8,4);R=obs[:,sl].reshape(8,64,8)
        C=U[4:].transpose(1,0,2,3);Y=R[4:].transpose(1,0,2)
        seen=Y[:,:,:3].copy()
        if b>=32:
            noisy=gen.integers(2,size=(64,4))
            seen+=gen.normal(size=(64,4,3))*np.where(noisy,3,.05)[:,:,None];gen.random(64)
        else:
            init=np.random.default_rng([seed,b,394])
            seen+=init.normal(size=(64,4,3))*np.where(init.integers(2,size=(64,4)),3,.05)[:,:,None]
        partial=np.concatenate([seen,Y[:,:,3:5]],2)
        if mask:Y[:,:,5:]+=123
        result=[path.step((U[:4],R[:4]),C,y,seen,a[i],target[i] if 80<=b<96 else None) for path,y in zip(paths,(partial,Y))]
        if b<96:continue
        def combine(j):return np.concatenate([result[0][j],result[1][j][:,:1]],1)
        sensory,device,messages=map(combine,[0,1,2])
        err=((sensory[:,:,:,5:]-Y[:,None,:,5:])**2).mean((2,3))
        ext=(device-target[i,None])**2
        log.append(np.stack([err,ext],1))
        signals.append(np.column_stack([amps[i],result[0][4],result[1][4]]))
        if b in [96,105,115,127]:
            for k in [0,int(err[:,0].argmax()),int(ext[:,0].argmax())]:
                details=[dict(gain=r[3][k],actual=r[4][k],x=r[5][k],h=r[6][k],upper=r[7][k],local=[t[k] for t in r[8]]) for r in result]
                examples.append(dict(b=b,k=k,msg=messages[k],truth=Y[k].copy(),pred=sensory[k],action=a[i][k],target=target[i][k],device=device[k],inputs=U[:,k],readings=R[:,k],seen=seen[k],details=details))
    l=np.vstack(log);s=l.mean(0)
    corr=np.corrcoef(np.vstack(signals).T)**2
    gates=np.column_stack([s[:,0,None]<=.9*s[:,1:3],s[:,0]<=1.25*s[:,5]+.01,s[:,0]<=1.1*s[:,4]+.01])
    return dict(seed=seed,score=s,corr=[np.diag(corr[:4,j:j+4]) for j in [4,8]],gates=gates,passes=bool(gates.all()),beats=bool(np.all(s[:,0]<=.9*s[:,3])),log=l,examples=examples)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(39400,39420)],default=lambda x:x.tolist(),allow_nan=False))
