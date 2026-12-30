"""Post hoc diagnostic. Predict individual pair codes from background alone."""
from pathlib import Path
import runpy,numpy as np
base=runpy.run_path(str(Path(__file__).with_name('run.py')))
from pm7.phase_v1 import expand
res=[]
for seed in range(35000,35020):
    x,Y,c,m,d,age,bg=base['world'](seed)
    pairs=np.column_stack([x[:-1],x[1:]])
    B=np.column_stack([expand(np.column_stack([bg[:-1],bg[1:]])),np.ones(len(bg)-1)])
    row=[]
    for y in Y:
        u=base['Paired'](pairs[:16384:2],y[:16384].reshape(-1,16))
        z=u.read(pairs)
        w=np.linalg.lstsq(B[:16384],z[:16384],rcond=None)[0]
        row.append(1-((B[17440:]@w-z[17440:])**2).sum()/((z[17440:]-z[17440:].mean(0))**2).sum())
    res.append(row)
print(np.mean(res,0),np.min(res,0),np.max(res,0))
