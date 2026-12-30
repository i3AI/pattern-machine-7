"""Post hoc. Compare the evidence within pure second-family windows with existing predictors."""
from run import field,truth,neighbors,ridge,here
import numpy as np,json
rows=json.loads((here/'results.json').read_text())
for rule in (2,3):
    result=[]
    for row in rows:
        z,ev,_,label=field(np.random.default_rng(row['seed']),24)
        stop=len(ev)//12*12
        def blocks(a):
            return a[:stop].reshape(-1,12,24,a.shape[-1]).transpose(0,2,1,3).reshape(-1,12,a.shape[-1])
        ok=(blocks(label[:,:,None])[:,:,0]==rule).all(1)&(blocks(np.broadcast_to(ev[:,None,None],(len(ev),24,1)))[:,:,0]<120).all(1)
        x=blocks(neighbors(z[:-1]))[ok]
        y=blocks(z[1:,:,None])[ok]
        w=ridge(x,y)
        bank=np.array(row['states'][0]['weights'])
        result.append([len(y),np.mean(((x@w-y)**2).mean((1,2))<=.02),np.mean(np.linalg.norm(w[:,:,0]-truth[rule],axis=1)<=.2),np.mean(((x@bank.T-y)**2).mean(1).min(1)<=.02),np.linalg.norm(ridge(x.reshape(-1,3),y.reshape(-1,1))[:,0]-truth[rule])])
    print(rule,np.mean(result,0))
