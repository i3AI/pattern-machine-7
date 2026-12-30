from pathlib import Path
import json,runpy,numpy as np
here=Path(__file__).resolve().parent
worlds=runpy.run_path(str(here.parent/'228/run.py'))['worlds']
def group(candidates,merge=True):
    out={};keys={};err=0.;dup=None
    for s,x in candidates:
        key=x.round(10).tobytes() if merge else s
        if key in keys:
            t=keys[key];err=max(err,float(abs(out[t]-x).max()))
            if dup is None:dup=[s,t]
        else:keys[key]=s;out[s]=x
    assert err<=1e-9
    return out,err,dup
def build(B,k,n):
    A=B;trace=[];mul=read=0
    for h in ([2,4,8] if k in ('pair','late') else range(2,9)):
        D=A if k in ('pair','late') else B
        merge=k!='full' and (k!='late' or h==8)
        mul+=int(np.count_nonzero(list(A.values()),axis=(0,1))@np.count_nonzero(list(D.values()),axis=(0,2)))
        count=len(A)*len(D)
        read+=count*n*n*merge
        A,e,d=group(((s+t,x@y) for s,x in A.items() for t,y in D.items()),merge)
        trace.append(dict(h=h,count=count,left=len(A),error=e,dup=d))
    return A,dict(trace=trace,mul=mul,read=read,stored=n*n*len(A),terms=np.count_nonzero(list(A.values())),candidates=len(A))
def back(B,y):
    A={'':y};mul=read=0;err=0
    for _ in range(8):
        mul+=len(A)*np.count_nonzero(list(B.values()));read+=2*len(A)*len(y)
        A,e,d=group((s+t,x@v) for s,x in B.items() for t,v in A.items())
        err=max(err,e)
    return A,mul,read,err
def run(j,name,P):
    n=len(P);B=dict(A=P[:,0],B=P[:,1])
    ops={};M={}
    for k in ['full','extend','late','pair']:ops[k],M[k]=build(B,k,n)
    Y=np.random.default_rng(15100+j).random((n,96))
    F=ops['full'];truth=np.array(list(F.values()))@Y;opt=truth.max(0)
    for k,A in ops.items():
        m=M[k];v=np.array(list(A.values()))@Y;ix=v.argmax(0)
        seq=np.array(list(A))[ix];actual=truth[np.searchsorted(list(F),seq),np.arange(n)[:,None],np.arange(96)]
        m.update(work=m['mul']+m['read']+96*m['terms'],single=m['mul']+m['read']+m['terms'],loss=float((opt-actual).max()),examples=[dict(seq=seq[:,i],pred=v[:,:,i].max(0),actual=actual[:,i]) for i in range(3)])
    m=M['back']=dict(mul=0,read=0,stored=0,loss=0.,examples=[],candidates=0,error=0.)
    for i,y in enumerate(Y.T):
        A,mul,read,err=back(B,y)
        v=np.array(list(A.values()));seq=np.array(list(A))[v.argmax(0)]
        actual=truth[np.searchsorted(list(F),seq),np.arange(n),i]
        m['loss']=max(m['loss'],float((opt[:,i]-actual).max()));m['error']=max(m['error'],err)
        m['mul']+=mul;m['read']+=read;m['candidates']+=len(A)/96
        if i==0:m['single']=mul+read
        if i<3:m['examples'].append(dict(seq=seq,pred=v.max(0),actual=actual))
    m['work']=m['mul']+m['read']
    assert max(a['loss'] for a in M.values())<=1e-9
    best=min(a['work'] for k,a in M.items() if k!='pair')
    return dict(seed=15100+j,world=name,n=n,models=M,goals=Y[:,:3].T,target=opt[:,:3].T,passed=M['pair']['work']<=.75*best,saved=min(M[k]['work'] for k in ['extend','late','pair'])<=.75*min(M[k]['work'] for k in ['full','back']),ratio=M['pair']['work']/M['full']['work'])
if __name__=='__main__':
    rows=[run(j,w,P) for j,(w,P,g) in enumerate(worlds())]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
