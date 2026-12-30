"""Write-once standalone experiment archives. Include all inherited integrated versions."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,sys
root=Path(__file__).resolve().parents[1]
n=int(sys.argv[1])
p=root/f'releases/pm7-{n}.zip'
folder=root/'experiments'/str(n)
files=[root/'requirements.txt',root/'pm7/integrated/README.md']
for r in range(434,n+1):
    files.extend((root/'pm7/integrated'/f'r{r}').glob('*.py'))
    d=root/'experiments'/str(r)
    files.extend(f for f in d.iterdir() if f.is_file() and (f.suffix in ['.py','.md','.txt'] or f.name=='baseline.json'))
with ZipFile(p,'x',compression=ZIP_DEFLATED) as z:
    for file in files:z.write(file,file.relative_to(root))
    hashes=[hashlib.sha256((root/f'experiments/{r}/results.json').read_bytes()).hexdigest() for r in range(434,n+1)]
    z.writestr('README.md','Run verify.py with the packages in requirements.txt from a fresh extraction. Rebuilds numerical results and runs the independent audits. The first regression compares the included 433 block scores. These source files use the project Python environment.\n')
    z.writestr('verify.py',"""import hashlib,sys,subprocess,os
from pathlib import Path
for n,expected in enumerate("""+repr(hashes)+""",434):
    here=Path(__file__).resolve().parent/'experiments'/str(n)
    path=here/'results.json'
    if path.exists():raise FileExistsError(path)
    for script in ['run.py','audit.py']:
        subprocess.run([sys.executable,'-B',script],cwd=here,env=dict(os.environ,VECLIB_MAXIMUM_THREADS='1'),check=True)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError(n)
    print('Verified',n,flush=True)
""")
