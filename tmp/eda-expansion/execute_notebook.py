from pathlib import Path
import json,sys,time
from jupyter_client import KernelManager
p=Path('notebooks/view_data.ipynb'); n=json.loads(p.read_text(encoding='utf-8'))
km=KernelManager(kernel_name='python3')
km.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
km.start_kernel(cwd=str(Path.cwd()))
kc=km.client();kc.start_channels();kc.wait_for_ready(timeout=60)
try:
 for i,c in enumerate(n['cells']):
  if c['cell_type']!='code':continue
  mid=kc.execute(''.join(c['source'])); outputs=[]
  while True:
   msg=kc.get_iopub_msg(timeout=120)
   if msg['parent_header'].get('msg_id')!=mid:continue
   typ=msg['header']['msg_type']; d=msg['content']
   if typ=='execute_input':c['execution_count']=d['execution_count']
   elif typ=='stream':outputs.append({'output_type':'stream','name':d['name'],'text':d['text']})
   elif typ in ('display_data','execute_result'):
    out={'output_type':typ,'data':d['data'],'metadata':d.get('metadata',{})}
    if typ=='execute_result':out['execution_count']=d['execution_count']
    outputs.append(out)
   elif typ=='error':raise RuntimeError(f'Cell {i}: '+d['ename']+': '+d['evalue'])
   elif typ=='status' and d['execution_state']=='idle':break
  c['outputs']=outputs
  print('Executed',i,flush=True)
 p.write_text(json.dumps(n,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
 print('Saved all outputs',flush=True)
finally:
 kc.stop_channels();km.shutdown_kernel(now=True)
