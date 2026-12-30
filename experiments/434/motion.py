import numpy as np
def world(seed):
    r=np.random.default_rng(seed)
    familiar=[0,1,2,4,8]
    states=np.concatenate([r.permutation(familiar) for _ in range(3)]+[r.permutation([i for i in range(16) if i not in familiar]),r.permutation(familiar)])
    sizes=r.integers(12,21,len(states));phase=np.repeat(np.arange(len(states)),sizes)
    n=len(phase)
    mat=np.linalg.qr(r.normal(size=(8,8)))[0]@np.diag(np.linspace(.65,1.35,8))@np.linalg.qr(r.normal(size=(8,8)))[0]
    signs=2*((states[phase,None]>>np.arange(4))&1)-1
    step=.94*np.exp(.75j*signs)
    noise=r.normal(size=(n*64+1,8))
    latent=noise.view(complex).copy()
    latent[1:]*=np.sqrt(1-.94**2)
    for i,v in enumerate(np.repeat(step,64,axis=0)):latent[i+1]+=latent[i]*v
    def sensor(u):return 2*np.tanh(u.view(float)@mat/2)
    y=sensor(latent)
    ref=sensor(latent[:-1].reshape(n,64,4)*step[:,None])
    return np.concatenate([np.ones((n,64,1)),y[:-1].reshape(n,64,8)],2),y[1:].reshape(n,64,8),states,phase,mat,ref

