"""Small F32 disk fixture matching P1 cpu_trace.cpp shapes. Not a loadable model."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gguf-py'))
import gguf

dest = Path(sys.argv[1])
if dest.exists():
    raise FileExistsError(dest)
w = gguf.GGUFWriter(dest,'deepseek2')
for l in range(1,5):
    for i,name in enumerate(('gate','up','down')):
        shape = (64,128,192) if i==2 else (64,192,128)
        t = np.arange(64*192*128,dtype=np.float32).reshape(shape)
        w.add_tensor(f'blk.{l}.ffn_{name}_exps.weight',t+i*1600000+l*3000000)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
