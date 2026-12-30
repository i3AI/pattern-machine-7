import numpy as np
from pm7.integrated.r519.questions import predict,lag
from pm7.integrated.r517.relations import steps

def test(y):
    p,w,z,f,actual=predict(y)
    x=lag(y,1)
    erased={}
    for a in range(0,len(y),1024):
        for t,h,_,_ in steps(x[a:a+1024],y[a:a+1024]):
            erased[a+t]=h[0]
    records=[]
    for t,h,H,log in steps(x,y):
        i=log['selected'];j=(i+1)%len(H)
        records.append((t,[h[0],H[j],h[3],np.eye(8)*h[0].trace()/8,erased.get(t,np.zeros((8,8)))],i,j,(log['counts']>0).sum()))
    times=np.array([r[0] for r in records]);prior=np.array([r[1] for r in records])
    log=np.array([r[2:] for r in records])
    forecasts=[]
    for l in [8,32]:
        ids=times[:,None]+np.arange(-l,0)
        X=x[ids][:,None];Y=y[ids][:,None]
        a=prior@X.swapaxes(-1,-2)
        W=np.linalg.solve(a@X+.25*np.eye(8),a@Y)
        forecasts.append(np.concatenate([np.zeros((32,5,8)),np.einsum('ti,tmij->tmj',x[32:],W.repeat(8,axis=0))]))
    u,v=forecasts;g=u+w[:,1,None,None]*(v-u)
    loc=p[:,1:2];out=loc+w[:,3,None,None]*(g-loc)
    np.testing.assert_allclose(out[:,0],p[:,2],atol=1e-10)
    return np.concatenate([out,loc],1),w[:,[0,1,3]],prior,log,np.stack(forecasts,1),f[:,:,0],z[:,[0,1,3]]
