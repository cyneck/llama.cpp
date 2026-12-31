"""Negative and fallback checks for the native driver."""
import os
import subprocess
import sys


def run(text,host='0',spec=''):
    return subprocess.run([sys.argv[1]],input=text,text=True,capture_output=True,
                          env=dict(os.environ,LLAMA_MOE_CACHE_IN_GRAPH=host,LLAMA_Q4_COST_NS=spec))


seq = '2 8 4 2\n'+'0 0 1\n1 0 1\n0 2 1\n0 3 1\n'*128
baseline = run(seq)
baseline.check_returncode()
for host,spec in [('1','1,2,3'),('0','invalid'),('0','0,1,0'),('','100,200,300')]:
    x = run(seq,host,spec)
    x.check_returncode()
    assert (x.stdout,x.stderr)==(baseline.stdout,baseline.stderr)
for bad in ['1 8 1 2\n','1 8 2 2\n0 0 -1\n','1 8 2 2\n0 1 8\n','1 8 2 2\n1 2 3\n','1 8 2 2\n0 1\n']:
    assert run(bad).returncode in (2,3,4)
print('4 fallback and 5 invalid input checks passed')
