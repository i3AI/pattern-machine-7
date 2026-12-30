from stream import *
from pm7.competition_v1 import alternatives,compare,pooled
here=Path(__file__).resolve().parent

def run(seed):
    rng,cmd,sign,d,dial,P,M,sensors=data(seed,True)
    a=cmd[:-32];target=a*sign[32:]+rng.normal(0,.05,len(a))
    cal=slice(4096,8192);tr=slice(8192,12256);te=slice(12288,None)
    z,msg,w=pooled(M,P,cal);old,wrong,ww=pooled(M,P,cal,(256,352))
    wm=fit(M[cal],dial[cal,None]);wp=fit(P[cal],d[cal,None])
    truth=alternatives(dial[:,None])
    pairs=[(msg,P),(z@wm,P@wp),(truth,d[:,None]),(truth,d[:,None]),(wrong,P)]
    signs=[];costs=[]
    for i,(x,y) in enumerate(pairs):
        h,g=compare(x,y,1 if i==3 else 32)
        signs.append(h);costs.append(g)
    signs=np.column_stack(signs)
    weights=[];pred=[];inputs=[]
    for i in range(6):
        X=np.column_stack([a,a*signs[:-32,i]]) if i<5 else a[:,None]
        v=fit(X[tr],target[tr]);weights.append(v);inputs.append(X[te]);pred.append(X[te]@v)
    pred=np.column_stack(pred);loss=(pred-target[te,None])**2;s=loss.mean(0)
    actual=sign[12288:-32];chosen=signs[12288:-32];acc=(chosen==actual[:,None]).mean(0)
    def example(i):
        q=int(12288+i)
        return dict(t=q,sensors=sensors(q),z=z[q],late=old[q],observed=P[q],motionTruth=truth[q],probeTruth=d[q],pairs=[[x[q],y[q]] for x,y in pairs],costs=[c[q] for c in costs],inputs=[v[i] for v in inputs],pred=pred[i],target=target[q],sign=sign[q],future=sign[q+32],chosen=signs[q])
    gates=(acc>=.8)&(s[:5]<=.8*s[5])
    return dict(seed=seed,score=s,accuracy=acc,weights=weights,maps=[w,wm,wp,ww],passes=bool(gates[0] and s[0]<=.85*s[4]),decoded=bool(gates[1]),dials=bool(gates[2]),viable=bool(gates[3] and acc[3]==1),examples=[example(i) for i in [0,512,len(pred)-1,loss[:,0].argmax(),int(np.argmax(chosen[:,0]!=actual))]],log=np.column_stack([target[te],pred,actual,chosen]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(40700,40720)],default=lambda x:x.tolist(),allow_nan=False))
