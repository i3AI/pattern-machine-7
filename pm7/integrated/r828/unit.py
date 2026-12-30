from pm7.integrated.r827.unit import *
def traces(agent,Z,T,s,delay):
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
    return np.stack(base),np.stack(full),np.stack(prior)

def design(M,Z,delay):
    t=np.log2(delay)/2
    phi=np.maximum(1-abs(t[:,None]-np.arange(3)),0)
    one=np.full((len(M),1),2.)
    def cross(f):return (phi[:,:,None]*np.hstack([f,one])[:,None]).reshape(len(M),-1)
    return cross(M.reshape(len(M),64)),2*phi,one,cross(Z)

def estimate(f,s,base,full,truth):
    n=len(truth);out=np.zeros(len(f)-n)
    d=(full[:n]-base[:n]).reshape(n,16)
    a=np.square(d).sum(1)
    b=(d*(truth-base[:n]).reshape(n,16)).sum(1)
    for j in range(4):
        m=s[:n]==j;test=s[n:]==j
        x=f[:n][m]
        w=np.linalg.solve(x.T@(x*a[m,None])+.01*len(x)*np.eye(x.shape[1]),x.T@b[m])
        out[test]=f[n:][test]@w
    return np.clip(out,0,1)
