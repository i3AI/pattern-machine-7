from pathlib import Path
import json,numpy as np,sys,base64,zlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r657.relay import View,Edge,message,rows,transfer
import copy
from concurrent.futures import ProcessPoolExecutor
def stream(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,196)
    bits=np.unpackbits(np.frombuffer((here.parent/'434/code.txt').read_bytes()[k*9216:(k+1)*9216],np.uint8)).reshape(6144,4,3)-.5
    img=pix[k,np.random.default_rng([651,k]).permutation(3072)[1506:1883]].ravel()[:6144*12].reshape(6144,4,3)/255-.5
    a,b=(bits,img) if k%2==0 else (img,bits)
    return np.vstack([a[:3072],b[:3072],a[3072:],b[3072:]]).transpose(0,2,1)
def simulate(k,x):
    V=[View() for _ in range(3)]
    E={(a,b):Edge() for a in range(3) for b in range(3) if a!=b}
    H=np.zeros((4,64,8));A=np.zeros((4,2,2,3));cases={};trace=[];past=[[],[],[]]
    for j in range(4):
        for n in range(304):
            t=j*3072+4+10*n;test=224<=n<288
            s=2*((k+j//2)%2 if test else n//16%2);d=2-s
            visible=[s] if test else [s,1]
            # Conservative skip at any boundary where a preceding reading might be absent.
            good=[v for v in visible if (n==0 or v in prev)]
            prev=visible
            M={v:message(x[t:t+8,v],V[v].m.i) for v in visible}
            trace.append([s,*[int(v.m.i) for v in V]])
            if test:
                if n==224:shadow=copy.deepcopy(V[1])
                mb=message(x[t:t+8,1],shadow.m.i)
                ctx=message(np.tile(V[s].total/max(V[s].count,1),(8,1)),V[s].m.i)
                pred,z=transfer(M[s],past[s][0],ctx,mb,V[d].total/max(V[d].count,1),E[s,1],E[1,d],E[s,d])
                y=x[t:t+8,d];loss=((pred-y)**2).mean((1,2));H[j,n-224]=loss
                diff=loss[0]-loss[2]
                if j not in cases or diff>cases[j][0]:
                    item=dict(t=t,s=s,m=M[s][0],b=mb[0],late=past[s][0][0],ctx=ctx[0],pred=pred[:,0],z=z[0],target=y[0],
                        W=[E[s,1].weights(),E[1,d].weights(),E[s,d].weights(),E[s,1].weights(5),E[1,d].weights(5)])
                    cases[j]=(diff,item if j not in cases else cases[j][1],item)
                shadow.learn(*rows(x[:,1],t))
            else:
                for h,(a,b) in enumerate([(s,1),(1,s)]):
                    if n>=104 and len(good)==2:
                        target=M[b][:,1:5];p=M[a]@E[a,b].weights()[:,1:5]
                        A[j,int(n>=288),h]+=np.r_[((p-target)**2).mean(),((V[b].total/max(1,V[b].count)-target)**2).mean(),1]
                    E[a,b].add(M[a],M[b])
                # Private comparison. Hidden readings teach only this separate outer map.
                E[s,d].add(M[s],message(x[t:t+8,d],0))
            for v in good:V[v].learn(*rows(x[:,v],t))
            for v in range(3):
                empty=np.zeros((8,25));empty[:,0]=1
                past[v]=(past[v]+[M.get(v,empty)])[-8:]
    cost=np.stack([H[[j for j in js if (k+j)%2==a]].mean((0,1)) for js in (range(4),range(2),range(2,4)) for a in range(2)])
    return dict(k=k,cost=cost,win=cost[:,0]<cost[:,2],edges=A,trace=trace,samples=[a for j in range(4) for a in cases[j][1:]]),H
def run(k):return simulate(k,stream(k))
def stats(rows):
    idx=np.random.default_rng([657,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

