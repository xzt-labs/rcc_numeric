#!/usr/bin/env python3
"""Compare generic RCC, Haswell-compiled scalar, Haswell AVX2/FMA and NumPy."""
from __future__ import annotations
import argparse, json, pathlib, statistics, subprocess, tempfile, time
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

SHAPES = ((384,256,384),(512,384,512),(768,512,768),(1024,768,1024))

def matrices(dtype,m,k,n):
    def make(rows,cols,seed):
        idx=np.arange(rows*cols,dtype=np.int64)
        vals=((idx*37+seed*19)%101)-50
        return vals.astype(dtype).reshape(rows,cols)/dtype(101)
    return make(m,k,11), make(n,k,17).T

def rcc(binary, mode, dtype, m,k,n,path):
    flag = "--numpy-compatible-avx2" if mode=="avx2" else "--numpy-compatible"
    out=subprocess.run([binary,flag,dtype,str(m),str(k),str(n),str(path)],
                       check=True,text=True,capture_output=True)
    row=[x for x in out.stdout.splitlines() if x.startswith("{")][-1]
    return json.loads(row)["elapsed_us"]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--generic-binary",required=True)
    ap.add_argument("--haswell-binary",required=True)
    ap.add_argument("--rounds",type=int,default=9)
    args=ap.parse_args()
    if args.rounds<5: raise SystemExit("--rounds must be >= 5")
    for exe in (args.generic_binary,args.haswell_binary):
        if not pathlib.Path(exe).is_file(): raise SystemExit(f"missing binary: {exe}")
    with threadpool_limits(limits=1):
        pools=threadpool_info()
        blas=[p for p in pools if p.get("user_api")=="blas"]
        if not blas or any(p.get("num_threads")!=1 for p in blas):
            raise SystemExit(f"BLAS single-thread limit not verified: {pools}")
        print(json.dumps({"numpy":np.__version__,"blas":blas,"rounds":args.rounds}))
        for dtype_name,dtype in (("f32",np.float32),("f64",np.float64)):
            for m,k,n in SHAPES:
                a,b=matrices(dtype,m,k,n)
                _=a@b
                with tempfile.NamedTemporaryFile(prefix="rcc-haswell-",suffix=".bin",delete=False) as f:
                    path=f.name
                samples={"generic":[],"haswell_scalar":[],"haswell_avx2_fma":[],"numpy":[]}
                try:
                    rcc(args.generic_binary,"scalar",dtype_name,m,k,n,path)
                    rcc(args.haswell_binary,"scalar",dtype_name,m,k,n,path)
                    rcc(args.haswell_binary,"avx2",dtype_name,m,k,n,path)
                    for rep in range(args.rounds):
                        order=("generic","haswell_scalar","haswell_avx2_fma","numpy")
                        if rep%2: order=tuple(reversed(order))
                        for method in order:
                            if method=="generic":
                                samples[method].append(rcc(args.generic_binary,"scalar",dtype_name,m,k,n,path))
                            elif method=="haswell_scalar":
                                samples[method].append(rcc(args.haswell_binary,"scalar",dtype_name,m,k,n,path))
                            elif method=="haswell_avx2_fma":
                                samples[method].append(rcc(args.haswell_binary,"avx2",dtype_name,m,k,n,path))
                            else:
                                t=time.perf_counter_ns(); result=a@b
                                samples[method].append((time.perf_counter_ns()-t)/1000)
                                del result
                    got=np.fromfile(path,dtype=dtype).reshape(m,n)
                    expected=a@b
                    abs_err=float(np.max(np.abs(got-expected)))
                    denom=np.maximum(np.abs(expected),np.finfo(dtype).tiny)
                    rel_err=float(np.max(np.abs(got-expected)/denom))
                    if not np.allclose(got,expected,rtol=5e-5 if dtype==np.float32 else 1e-12,
                                       atol=5e-6 if dtype==np.float32 else 1e-13):
                        raise RuntimeError(f"numerical mismatch: {dtype_name} {m}x{k}x{n}")
                    med={key:statistics.median(vals) for key,vals in samples.items()}
                    print(json.dumps({"dtype":dtype_name,"shape":[m,k,n],"median_us":med,
                        "haswell_scalar_over_generic":med["haswell_scalar"]/med["generic"],
                        "avx2_over_generic":med["haswell_avx2_fma"]/med["generic"],
                        "avx2_over_numpy":med["haswell_avx2_fma"]/med["numpy"],
                        "max_abs_error":abs_err,"max_rel_error":rel_err,"samples_us":samples}),flush=True)
                finally:
                    pathlib.Path(path).unlink(missing_ok=True)

if __name__=="__main__": main()
