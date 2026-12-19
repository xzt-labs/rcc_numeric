#!/usr/bin/env python3
"""Repeated benchmark for Haswell register microtile and M/N cache-block sizes."""
import argparse
import json
import pathlib
import statistics
import subprocess
import tempfile
import time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

SHAPES = ((384,256,384),(512,384,512),(768,512,768),
          (383,255,383),(385,257,385))
DTYPES = (("f32",np.float32),("f64",np.float64))
# (MR, NR, BM, BN); (0,0) means one whole-matrix block.
CONFIGS = (
    (2,2,0,0),
    (2,2,16,16),
    (2,2,32,32),
    (2,2,64,64),
    (2,4,32,64),
    (2,4,64,64),
    (4,2,64,32),
    (4,2,64,64),
)

def matrices(dtype,m,k,n):
    def make(rows,cols,seed):
        x=np.arange(rows*cols,dtype=np.int64)
        return (((x*37+seed*19)%101)-50).astype(dtype).reshape(rows,cols)/dtype(101)
    return make(m,k,11),make(n,k,17).T

def run(exe,dtype,config,m,k,n,path):
    mr,nr,bm,bn=config
    cmd=[exe,dtype,str(mr),str(nr),str(bm),str(bn),
         str(m),str(k),str(n),str(path)]
    p=subprocess.run(cmd,check=True,text=True,capture_output=True)
    return float(json.loads(p.stdout)["elapsed_us"])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--binary",required=True)
    ap.add_argument("--rounds",type=int,default=9)
    ap.add_argument("--only-large",action="store_true")
    args=ap.parse_args()
    if args.rounds<5:
        raise SystemExit("--rounds must be >=5")
    with threadpool_limits(limits=1):
        pools=threadpool_info()
        if not pools or any(p.get("num_threads")!=1 for p in pools):
            raise SystemExit(f"BLAS thread limit not verified: {pools}")
        print(json.dumps({"blas_pools":pools,"rounds":args.rounds}),flush=True)
        shapes=SHAPES[:3] if args.only_large else SHAPES
        for name,dtype in DTYPES:
            for m,k,n in shapes:
                a,b=matrices(dtype,m,k,n)
                expected=a@b
                samples={str(c):[] for c in CONFIGS}
                with tempfile.NamedTemporaryFile(delete=False) as f:
                    path=f.name
                try:
                    for r in range(args.rounds):
                        order=list(CONFIGS)
                        if r%2: order.reverse()
                        for cfg in order:
                            samples[str(cfg)].append(run(args.binary,name,cfg,m,k,n,path))
                    results=[]
                    for cfg in CONFIGS:
                        # Validate each candidate independently after timing.
                        run(args.binary,name,cfg,m,k,n,path)
                        raw=np.fromfile(path,dtype=dtype)
                        if raw.size!=m*n:
                            raise RuntimeError(f"wrong output size {name} {m}x{k}x{n} {cfg}")
                        got=raw.reshape(m,n)
                        if not np.allclose(got,expected,rtol=5e-5 if dtype==np.float32 else 1e-12,
                                           atol=5e-6 if dtype==np.float32 else 1e-13):
                            raise RuntimeError(f"numerical mismatch {name} {m}x{k}x{n} {cfg}")
                        med=statistics.median(samples[str(cfg)])
                        results.append({"config":cfg,"median_us":med,
                                        "samples_us":samples[str(cfg)],
                                        "vs_numpy":None})
                    numpy_samples=[]
                    for _ in range(args.rounds):
                        t0=time.perf_counter_ns()
                        numpy_result=a@b
                        numpy_samples.append((time.perf_counter_ns()-t0)/1000)
                    numpy_us=statistics.median(numpy_samples)
                    for result in results:
                        result["vs_numpy"]=result["median_us"]/numpy_us
                    fastest=min(results,key=lambda x:x["median_us"])
                    print(json.dumps({"dtype":name,"shape":[m,k,n],
                        "numpy_us":numpy_us,"numpy_samples_us":numpy_samples,"fastest":fastest,
                        "candidates":results}),flush=True)
                finally:
                    pathlib.Path(path).unlink(missing_ok=True)

if __name__=="__main__":
    main()
