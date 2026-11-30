from pathlib import Path
import json
import numpy as np
from cerebras.sdk.runtime.sdkruntimepybind import SdkCompileArtifacts, SdkRuntime, SdkTarget, SimfabConfig, get_platform
plat=get_platform(None,SimfabConfig(num_threads=1,suppress_trace=True),SdkTarget.WSE3)
dev=SdkRuntime(SdkCompileArtifacts('out').add_port_mapping('out/out_port_map.json'),plat,memcpy_required=False,msg_level='INFO')
dev.load()
dev.run()
rows=[]
try:
 ports=[(dev.get_port_id(f'rx{i}_port'),dev.get_port_id(f'tx{i}_port')) for i in range(2)]
 for i,(_,tx) in enumerate(ports):
  buf=np.zeros(2,'u4');dev.receive(tx,buf,2,nonblock=False);assert buf.tolist()==[i<<16,32]
 # Both ports request replica zero. The second region must reject this tag,
 # while the first region still reports successful completion.
 replies=[np.full(2,77,'u4') for _ in ports]
 reads=[dev.receive(tx,buf,2,nonblock=True) for (_,tx),buf in zip(ports,replies)]
 for rx,_ in ports:
  dev.send(rx,np.array([1],'u4'),1,nonblock=False)
 for read,buf in zip(reads,replies):
  dev.task_wait(read);rows.append(buf.tolist())
 assert rows==[[1,32],[0xffffffff,0]],rows
finally:
 dev.stop()
Path('result.json').write_text(json.dumps(dict(backend='SDK simulator',command_words=[1,1],observed=rows,stopped=True),indent=2)+'\n')
