"""Tiny deterministic GGUF layout fixture and a deliberate held-out phase change."""
from pathlib import Path
import sys
import struct
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gguf-py'))
import gguf


def fixture(folder):
    folder.mkdir()
    writer = gguf.GGUFWriter(folder/'layout.gguf','llama')
    for l in range(2):
        for i,name in enumerate(('gate','up','down')):
            t = np.arange(16*128*128,dtype=np.float32).reshape(16,128,128)
            writer.add_tensor(f'blk.{l}.ffn_{name}_exps.weight',t+i*300000+l*1000000)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with (folder/'fixture.trace').open('wb') as f:
        f.write(b'MCT1'+struct.pack('<8I2d3QI3Q',2,2,1,0,16,2,0,1,1,1,
                                    32*3*65536,32*3*65536,4096,3,65536,65536,65536))
        for i in range(64):
            e = 2*(i%8)
            t = (e+(4 if i>=60 else 2))%16
            f.write(struct.pack('<5i',0,2,2,e,e+1))
            f.write(struct.pack('<5i',1,2,2,t,t+1))


if __name__=='__main__':
    fixture(Path(sys.argv[1]))
