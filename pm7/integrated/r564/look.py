import numpy as np
from pm7.integrated.r546.unit import Unit

def patch(x,n):
    return x.reshape(7,28//n,n,28//n,n).transpose(0,1,3,2,4).reshape(7,-1,n*n)
def unpatch(x):
    return x.reshape(7,14,14,2,2).transpose(0,1,3,2,4).reshape(7,28,28)
def inspect(noisy,fine,slow,random,diagnostic):
    a=patch(noisy,4)
    b=((a-patch(fine,4))**2).mean(2)
    c=(a.mean(2)-slow)**2
    wrong=(a.mean(2)-np.roll(slow.reshape(7,7,7),3,2).reshape(7,49))**2
    score=np.stack([b[0]+c[0],b[1],b[2]+wrong[2],c[3],random,np.zeros(49),diagnostic])
    mask=np.zeros_like(score,bool)
    np.put_along_axis(mask,np.argsort(-score,axis=1,kind='stable')[:,:8],True,axis=1)
    mask[5]=False
    return mask,score
def run_stream(y,obs,random):
    fine=Unit(np.zeros((7,8,4)));slow=Unit(np.zeros((7,16,1)))
    pending={};last=None
    for t,image in enumerate(obs):
        noisy=np.broadcast_to(image,(7,28,28))
        if t>=8 and t%2==0:
            F=unpatch(ticket[2]).clip(0,1)
            C=pending[t][2][:,:,0].clip(0,1)
            oracle=((y[t]-image)**2).reshape(7,4,7,4).mean((1,3)).flatten()
            mask,score=inspect(noisy,F,C,random[t],oracle)
            full=mask.reshape(7,7,7).repeat(4,1).repeat(4,2)
            acquired=np.where(full,y[t],noisy)
        else:acquired=noisy
        raw=patch(acquired,2)
        if t>=2:fine.observe(ticket,raw)
        if t:
            x=np.concatenate([last,raw],2)
            ticket=fine.issue(x,np.zeros_like(raw))
        last=raw
        if t>=2 and t%2==0:
            if t in pending:slow.observe(pending.pop(t),patch(acquired,4).mean(2,keepdims=True))
            msg=x.reshape(7,14,14,2,4).mean(-1).reshape(7,7,2,7,2,2).transpose(0,1,3,2,4,5).reshape(7,49,8)
            if t>=4:
                z=np.concatenate([previous,msg],2)
                pending[t+4]=slow.issue(z,np.zeros((7,49,1)))
            previous=msg
            if t>=8:yield t,F,C,mask,score,acquired,unpatch(ticket[2]).clip(0,1),pending[t+4][2][:,:,0].clip(0,1)

