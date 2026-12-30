import numpy as np
from pm7.integrated.r502.loop import support
def norm(v):
    a=(v+1e-8)**-8
    return a/a.sum(-1,keepdims=True)

def run_stream(x,times):
    left=x[:512].reshape(8,64,8);right=x[1:513].reshape(8,64,8)
    G=np.tile(left.transpose(0,2,1)@left+np.eye(8),(2,1,1,1))
    C=np.tile(left.transpose(0,2,1)@right,(2,1,1,1))
    W=np.tile(np.linalg.solve(G[0],C[0]),(4,1,1,1))
    g=np.tile(np.eye(9),(4,1,1));c=np.zeros((4,9,8))
    loss=np.ones((4,8));history=[];counter=0
    decay=(15/16)**np.arange(16)
    def segment(v,score):
        nonlocal W,loss,G,C,history,counter
        errors=[];credits=np.zeros(8)
        for j in range(0,len(v)-1,16):
            a=v[j:j+16];b=v[j+1:j+17];a=a[:len(b)]
            forecast=(a@W).transpose(2,0,1,3)
            err=((forecast-b[:,None,None])**2).mean(-1)
            if j==0:teacher=norm(err.mean(0))
            prev=[loss]
            for e in err:prev.append((prev[-1]*15+e)/16)
            loss=prev[-1]
            if score and 16<=j<192:
                y=(forecast*norm(np.array(prev[:-1]))[:,:,:,None]).sum(2)
                errors.append(((y-b[:,None])**2).mean((0,2)))
            if len(b)<16:continue
            credit=norm(err[:,1].mean(0))
            weights=np.stack([credit,np.full(8,.125)])
            credits+=credit
            ga=a.T@a;ca=a.T@b
            G+=weights[:,:,None,None]*ga;C+=weights[:,:,None,None]*ca
            W[1:3]=np.linalg.solve(G,C)
            history=(history+[(ga,ca)])[-4:]
            counter+=1
            if counter%4==0:
                W[3,(counter//4-1)%8]=np.linalg.solve(np.eye(8)+sum(h[0] for h in history),sum(h[1] for h in history))
        return teacher,np.mean(errors,axis=0) if score else None,credits
    segment(x[512:times[0]+1],False)
    local=np.full((4,8),.125);tracking=np.ones((4,2))
    for i,t in enumerate(times):
        f=np.column_stack([np.ones(4),8*norm(loss)])
        est=np.maximum((f[:,None]@np.linalg.solve(g,c))[:,0],0)
        slow=np.divide(est,est.sum(1,keepdims=True),out=np.full((4,8),.125),where=est.sum(1,keepdims=True)>0)
        s=t+128
        raw=x[s]@W
        alpha=1/(1+((tracking[:,0]+1e-8)/(tracking[:,1]+1e-8))**4)
        weights=np.stack([slow,local,alpha[:,None]*slow+(1-alpha[:,None])*local],1)
        out=weights@raw
        cost=((out-x[s+1])**2).mean(2)
        tracking+=(cost[:,:2]-tracking)/8
        stop=times[i+1] if i+1<len(times) else len(x)-1
        target,fast,credits=segment(x[s:stop+1],True)
        g+=f[:,:,None]*f[:,None,:]
        c+=f[:,:,None]*8*target[:,None,:]
        local=local+(target-local)/(i+1)
        yield dict(t=t,fast=fast,cost=cost,alpha=alpha,credits=credits,input=f[:,1:]/8,target=target,
                   x=x[s],y=x[s+1],raw=raw,weights=weights,out=out)

