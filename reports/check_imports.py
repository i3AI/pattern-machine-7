"""Check explicit pm7 imports in experiment scripts without running experiments."""
import ast,sys
from pathlib import Path
from importlib import import_module
from collections import defaultdict
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
missing=defaultdict(set)
checked=set()
for f in sorted((root/'experiments').glob('[0-9][0-9][0-9]/*.py')):
    for node in ast.walk(ast.parse(f.read_text())):
        if isinstance(node,ast.ImportFrom) and (node.module or '').startswith('pm7.'):
            checked.add(f.parent.name)
            try:
                lib=import_module(node.module)
            except ImportError as err:
                missing[node.module+' via '+str(err).split(' (')[0]].add(f.parent.name)
                continue
            for item in node.names:
                if item.name!='*' and not hasattr(lib,item.name):
                    missing[node.module+'.'+item.name].add(f.parent.name)
print(len(checked),'experiment directories have explicit pm7 imports')
for key,nums in sorted(missing.items()):
    print(key,', '.join(sorted(nums)))
fail=sorted(set().union(*missing.values()))
print(len(fail),'directories with unresolved imports',', '.join(fail))
sys.exit(int(bool(fail)))
