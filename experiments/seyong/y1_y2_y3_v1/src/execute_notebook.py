"""Execute with a project-bound kernel and save notebook output after every cell."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['PYTHONHASHSEED'] = '20261119'
os.environ['MPLBACKEND'] = 'Agg'
os.environ['JUPYTER_PATH'] = str(ROOT / 'runtime' / 'jupyter' / 'share' / 'jupyter')
from ipykernel.kernelspec import install
import nbformat
from nbclient import NotebookClient

install(kernel_name='plcm-full',display_name='PLCM full (Python)',prefix=str(ROOT/'runtime'/'jupyter'))
kernel = ROOT/'runtime'/'jupyter'/'share'/'jupyter'/'kernels'/'plcm-full'/'kernel.json'
spec = json.loads(kernel.read_text(encoding='utf-8'))
spec['argv'][0] = sys.executable
spec['env'] = {k:os.environ[k] for k in ('PYTHONHASHSEED','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','MPLBACKEND')}
kernel.write_text(json.dumps(spec),encoding='utf-8')
path = ROOT/'세용_Y1_Y2_Y3_전체10000기사.ipynb'
if not path.exists():
    from build_notebook import main
    main()
notebook=nbformat.read(path,as_version=4)

def save():
    stage=path.with_suffix('.ipynb.tmp')
    nbformat.write(notebook,stage)
    stage.replace(path)

def started(cell,cell_index,**kwargs):
    if cell.cell_type=='code': print(f'Executing code cell {cell_index}',flush=True)

def finished(cell,cell_index,**kwargs):
    save()

client=NotebookClient(notebook,kernel_name='plcm-full',timeout=21600,
    resources={'metadata':{'path':str(ROOT)}},on_cell_start=started,on_cell_executed=finished)
try:
    client.execute()
finally:
    save()
print('EXECUTED_FULL_NOTEBOOK',path,flush=True)
