"""Exploratory check of nearest neighbors on original 097 inputs."""
from pathlib import Path
import numpy as np
source=Path(__file__).with_name('run.py').read_text().split('    def change')[0]
exec(source+'''    a=abs(r[::2]-r[1::2])
    C=np.corrcoef(a.T)
    same=true[:,None]==true
    np.fill_diagonal(C,-np.inf)
    return C[np.triu(same,1)].mean(),C[~same].mean(),np.sum(true[C.argmax(1)]==true)
''')
for seed in range(1900,1920):print(seed,*run(seed))
