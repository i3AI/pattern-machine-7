"""Close the prediction loop without updating weights from imputed observations."""
import numpy as np
from .downward_v1 import join

def rollout(x,forecast,projection,tail,down,evidence,gain):
    # Three evolving histories and one held initial history.
    history=np.repeat(tail[None],4,axis=0)
    out=[];priors=[];context=[]
    for i,u in enumerate(x):
        h=history.mean(1)
        prior=join(np.broadcast_to(u,(4,len(u))),h)@down
        corrected=prior+gain[i]*(evidence[i]-prior)
        upward=np.stack([corrected[0],prior[1],evidence[i]])
        change=(u[None,:,None]*(upward-forecast[i])[:,None,:]).reshape(3,-1)@projection
        history[:3]=np.concatenate([history[:3,1:],change[:,None]],1)
        out.append(corrected);priors.append(prior);context.append(h)
    return np.array(out),np.array(priors),np.array(context)
