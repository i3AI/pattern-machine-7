from pm7.integrated.r828.unit import *
def replay(agent,Z,T,s,delay):
    (M,F,_),(L,G,_)=Z
    h=agent.h[1:2].copy()
    base=[];full=[];prior=[]
    for i,j in enumerate(s):
        p,v,u=agent.forecast(.9*h,M[i],F[i])
        new=agent.observe(.9*h,v,u,s[i:i+1],T[i,0,j][None])
        past=.9*h*.9**int(delay[i])
        endpoints=agent.forecast(np.concatenate([past,past+(new-.9*h)]),L[i],G[i])[0]
        base.append(endpoints[0,j]);full.append(endpoints[1,j]);prior.append(p[0,j])
        h=new*.9**int(delay[i])
    return h,np.stack(base),np.stack(full),np.stack(prior)


def deploy(agent,h,Z,T,s,age,confidence,blind,direct):
    (M,F,_),(L,G,_)=Z
    h=np.repeat(h,6,axis=0)
    j=np.arange(6)
    forecasts=[];prior=[];baseline=[];full=[]
    ranks=np.stack([confidence,blind,np.eye(4)[s],np.roll(confidence,1,axis=1),direct,confidence],1)
    choices=ranks.argmax(2)
    weights=confidence[np.arange(len(s))[:,None],choices]
    weights[:,-1]=.9**age
    for i,a in enumerate(choices):
        h*=.9
        p,v,u=agent.forecast(h,M[i],F[i])
        new=agent.observe(h,v,u,a,T[i,0,a])
        past=h*.9**age
        b,f=np.split(agent.forecast(np.concatenate([past,past+(new-h)]),L[i],G[i])[0],2)
        forecasts.append(b+weights[i,:,None,None,None]*(f-b))
        prior.append(p[j,a]);baseline.append(b[j,a]);full.append(f[j,a])
        h=new*.9**age
    return dict(P=forecasts,U=prior,B=baseline,H=full,W=weights,A=choices,R=ranks)

