from motion import world,Path,np,json
from pm7.paired_v1 import Bank,Bridge
from pm7.phase_v1 import fit
here=Path(__file__).resolve().parent

def probes(r,dial,b,bg):
    n=len(dial);x=r.normal(size=(n,4))
    h=x@np.linalg.qr(r.normal(size=(4,4)))[0]
    theta=np.clip((np.arange(n)-8192)/4096,0,1)*np.pi/2
    co,si=np.cos(theta)[:,None],np.sin(theta)[:,None]
    j=np.kron(np.eye(2),[[0,1],[-1,0]])
    k=np.kron([[0,1],[-1,0]],np.diag([1,-1]))
    assert not (j@k+k@j).any()
    y=dial[:,None]*(co*h+si*(h@j))+(bg[:,None]*co+b[:,None]*si)*(h@k)+r.normal(0,.10,h.shape)
    u=r.normal(size=(8,n*8,4));out=[]
    for a,z in zip(u,np.column_stack([x,y]).T):
        w=np.linalg.qr(r.normal(size=(4,2)))[0]
        out.append(a@w[:,0]+np.repeat(z,8)*(a@w[:,1])+r.normal(0,.05,len(a)))
    return u,np.array(out)[:,:,None],bg,np.column_stack([x,y])

def encode(x,y,k,disconnect=False):
    net=Bank(x.shape[-1],y.shape[-1]);codes=[];history=[]
    for b in range(256):
        i=slice(b*64*k,(b+1)*64*k)
        if disconnect and b>=128:break
        m,z,p,f=net.step(x[:,i],y[:,i])
        codes.append(m);history.append((z,p,f))
    return np.vstack(codes),history

