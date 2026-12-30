from source import world,Unit,np,json,Path
from pm7.downward_v2 import Map,join
here=Path(__file__).resolve().parent

class Vision:
    def __init__(self):
        self.upper=Unit(4,4,1)
        self.models=[Map(n,4) for n in [8,68,4,4]]
        self.decoders=[Map(4,2) for _ in range(4)]
        self.reader=Map(4,1)
        self.tail=np.zeros((136,17))
    def step(self,z,b,prev,now,a,target):
        x,y=z[:,:4],z[:,4:]
        m,_,g,p=self.upper.observe(x,y)
        history=np.vstack([self.tail,np.column_stack([m,g])])
        self.tail=history[-136:]
        averages=np.lib.stride_tricks.sliding_window_view(history[:-1],8,axis=0).mean(-1)
        h=averages[128:,:1];old=averages[:64,:1]
        features=[join(x,h),join(x,averages[128:,1:]),x,prev_states(self,z)]
        msgs=np.stack([v@u.w for v,u in zip(features,self.models)]+[join(x,old)@self.models[0].w,y],1)
        predictions=[]
        for j,u in enumerate(self.decoders):
            light=prev[:,j]
            predictions.append((light@u.w[:2])[:,None]+msgs[:,:,j,None]*(light@u.w[2:])[:,None])
        pred=np.stack(predictions,2)
        device=a[:,None]*(msgs@self.reader.w[:,0])
        if b>=32:
            for v,u in zip(features,self.models):u.update(v,y)
            for j,u in enumerate(self.decoders):u.update(join(prev[:,j],y[:,j,None]),now[:,j])
        if 128<=b<160:self.reader.update(a[:,None]*y,target[:,None])
        return pred,device,msgs,p,averages[128:],old

def prev_states(model,z):
    out=np.vstack([getattr(model,'last',np.zeros(4)),z[:-1,4:]])
    model.last=z[-1,4:].copy()
    return out

def run(seed,mask=False):
    frames,vel,_,cmd,_=world(seed)
    if mask:frames[12289:,4:]+=5
    rng=np.random.default_rng([seed,395]);v=rng.normal(size=4);v/=np.linalg.norm(v)
    target=cmd*(vel[:,4:]@v)+rng.normal(0,.05,len(cmd))
    lower=[Unit(2,2,1) for _ in range(8)]
    paths=[Vision(),Vision()]
    log=[];examples=[]
    for b in range(256):
        i=slice(b*64,b*64+64)
        prev,now=frames[:-1][i],frames[1:][i]
        parts=[u.observe(prev[:,j],now[:,j]) for j,u in enumerate(lower)]
        z=np.column_stack([p[0] for p in parts])
        area=prev[:,:,0]*now[:,:,1]-prev[:,:,1]*now[:,:,0]
        res=[u.step(states,b,prev[:,4:],now[:,4:],cmd[i],target[i]) for u,states in zip(paths,[z,area])]
        if b<160:continue
        def combine(j):return np.concatenate([res[0][j],res[1][j][:,:1]],1)
        pred,device,msgs=map(combine,[0,1,2])
        err=((pred-now[:,None,4:])**2).mean((2,3))
        ext=(device-target[i,None])**2
        log.append(np.stack([err,ext],1))
        if b in [160,191,192,220,255]:
            for k in [0,int(err[:,0].argmax()),int(ext[:,0].argmax())]:
                examples.append(dict(t=b*64+k,prev=prev[k],now=now[k],local=[p[3][k] for p in parts],z=z[k],area=area[k],upper=[r[3][k] for r in res],context=[r[4][k] for r in res],old=res[0][5][k],msg=msgs[k],pred=pred[k],cmd=cmd[i][k],target=target[i][k],device=device[k]))
    log=np.vstack(log)
    score=np.stack([log[:2048].mean(0),log[2048:].mean(0)])
    def check(s):
        return np.column_stack([s[:,0,None]<=.9*s[:,2:5],s[:,0]<=1.25*s[:,1]+.005,s[:,0]<=1.50*s[:,6]+.005])
    return dict(seed=seed,score=score,log=log,examples=examples,gates=check(score[1]),passes=bool(check(score[1]).all()),familiar=bool(check(score[0]).all()))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(39500,39520)],default=lambda x:x.tolist(),allow_nan=False))
