#!/usr/bin/env python3
"""Compare Haswell 2xN AVX2/FMA microkernel with RCC and single-thread NumPy."""
import argparse, json, pathlib, statistics, subprocess, tempfile, time
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

SHAPES=((384,256,384),(512,384,512),(768,512,768),(1024,768,1024),(383,255,383),(385,257,385))
EDGE_SHAPES=((1,1,1),(1,7,9),(3,9,7),(5,1,3),(2,0,3),(2,3,0),(0,3,2),(0,0,0))
def matrices(dtype,m,k,n):
    def make(r,c,s):
        x=np.arange(r*c,dtype=np.int64)
        return (((x*37+s*19)%101)-50).astype(dtype).reshape(r,c)/dtype(101)
    return make(m,k,11),make(n,k,17).T
def run(exe,mode,dtype,m,k,n,path):
    if mode in ("micro","register","tile"):
        cmd=[exe,"--run-tile" if mode=="tile" else ("--run-register" if mode=="register" else "--run"),dtype,str(m),str(k),str(n),str(path)]
    else:
        flag="--numpy-compatible-avx2" if mode=="avx2" else "--numpy-compatible"
        cmd=[exe,flag,dtype,str(m),str(k),str(n),str(path)]
    p=subprocess.run(cmd,check=True,text=True,capture_output=True)
    return json.loads([x for x in p.stdout.splitlines() if x.startswith("{")][-1])["elapsed_us"]
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--generic-binary",required=True)
    ap.add_argument("--haswell-binary",required=True)
    ap.add_argument("--microkernel-binary",required=True)
    ap.add_argument("--rounds",type=int,default=9)
    ap.add_argument("--skip-edge-cases",action="store_true",help="skip tiny and zero-size correctness cases")
    a=ap.parse_args()
    if a.rounds<5: raise SystemExit("--rounds must be >=5")
    with threadpool_limits(limits=1):
        pools=[p for p in threadpool_info() if p.get("user_api")=="blas"]
        if not pools or any(p["num_threads"]!=1 for p in pools): raise SystemExit("BLAS single-thread limit not verified")
        print(json.dumps({"numpy":np.__version__,"blas":pools,"rounds":a.rounds}))
        for dn,dt in (("f32",np.float32),("f64",np.float64)):
            for m,k,n in SHAPES:
                x,y=matrices(dt,m,k,n); _=x@y
                with tempfile.NamedTemporaryFile(delete=False) as f: path=f.name
                methods=("generic","haswell_scalar","old_avx2","microkernel","register_gather","register_dot_2x2","numpy")
                samples={z:[] for z in methods}
                try:
                    for r in range(a.rounds):
                        order=list(methods)
                        if r%2: order.reverse()
                        for z in order:
                            if z=="generic": v=run(a.generic_binary,"scalar",dn,m,k,n,path)
                            elif z=="haswell_scalar": v=run(a.haswell_binary,"scalar",dn,m,k,n,path)
                            elif z=="old_avx2": v=run(a.haswell_binary,"avx2",dn,m,k,n,path)
                            elif z=="microkernel": v=run(a.microkernel_binary,"micro",dn,m,k,n,path)
                            elif z=="register_gather": v=run(a.microkernel_binary,"register",dn,m,k,n,path)
                            elif z=="register_dot_2x2": v=run(a.microkernel_binary,"tile",dn,m,k,n,path)
                            else:
                                t=time.perf_counter_ns(); result=x@y
                                v=(time.perf_counter_ns()-t)/1000
                            samples[z].append(v)
                    # Re-run the candidate last so alternating benchmark order
                    # cannot make the final output file belong to another kernel.
                    run(a.microkernel_binary,"tile",dn,m,k,n,path)
                    raw=np.fromfile(path,dtype=dt)
                    if raw.size != m*n: raise RuntimeError(f"wrong output size: {raw.size} != {m*n}")
                    got=raw.reshape(m,n); expected=x@y
                    ae=float(np.max(np.abs(got-expected))) if got.size else 0.0
                    re=float(np.max(np.abs(got-expected)/np.maximum(np.abs(expected),np.finfo(dt).tiny))) if got.size else 0.0
                    if not np.allclose(got,expected,rtol=5e-5 if dt==np.float32 else 1e-12,
                                       atol=5e-6 if dt==np.float32 else 1e-13):
                        raise RuntimeError(f"numerical mismatch {dn} {m}x{k}x{n}")
                    med={z:statistics.median(v) for z,v in samples.items()}
                    print(json.dumps({"dtype":dn,"shape":[m,k,n],"median_us":med,
                      "microkernel_over_generic":med["microkernel"]/med["generic"],
                      "microkernel_over_old_avx2":med["microkernel"]/med["old_avx2"],
                      "microkernel_over_numpy":med["microkernel"]/med["numpy"],
                      "register_gather_over_generic":med["register_gather"]/med["generic"],
                      "register_gather_over_old_avx2":med["register_gather"]/med["old_avx2"],
                      "register_gather_over_numpy":med["register_gather"]/med["numpy"],
                      "register_dot_2x2_over_generic":med["register_dot_2x2"]/med["generic"],
                      "register_dot_2x2_over_old_avx2":med["register_dot_2x2"]/med["old_avx2"],
                      "register_dot_2x2_over_numpy":med["register_dot_2x2"]/med["numpy"],
                      "max_abs_error":ae,"max_rel_error":re,"samples_us":samples}),flush=True)
                finally: pathlib.Path(path).unlink(missing_ok=True)
            if not a.skip_edge_cases:
                for m,k,n in EDGE_SHAPES:
                    x,y=matrices(dt,m,k,n); expected=x@y
                    with tempfile.NamedTemporaryFile(delete=False) as f: path=f.name
                    try:
                        # Correctness only: process startup dominates tiny/empty cases.
                        tile_us=run(a.microkernel_binary,"tile",dn,m,k,n,path)
                        raw=np.fromfile(path,dtype=dt)
                        if raw.size != m*n: raise RuntimeError(f"tile output size mismatch for {dn} {m}x{k}x{n}")
                        got=raw.reshape(m,n)
                        if not np.allclose(got,expected,rtol=5e-5 if dt==np.float32 else 1e-12,
                                           atol=5e-6 if dt==np.float32 else 1e-13):
                            raise RuntimeError(f"tile numerical mismatch {dn} {m}x{k}x{n}")
                        generic_us=run(a.generic_binary,"scalar",dn,m,k,n,path)
                        raw=np.fromfile(path,dtype=dt)
                        if raw.size != m*n: raise RuntimeError(f"generic output size mismatch for {dn} {m}x{k}x{n}")
                        ref=raw.reshape(m,n)
                        if not np.allclose(ref,expected,rtol=5e-5 if dt==np.float32 else 1e-12,
                                           atol=5e-6 if dt==np.float32 else 1e-13):
                            raise RuntimeError(f"generic numerical mismatch {dn} {m}x{k}x{n}")
                        print(json.dumps({"edge_case":True,"dtype":dn,"shape":[m,k,n],
                          "register_dot_2x2_us":tile_us,"generic_us":generic_us,
                          "output_elements":m*n,
                          "max_abs_error":float(np.max(np.abs(got-expected))) if got.size else 0.0}),flush=True)
                    finally: pathlib.Path(path).unlink(missing_ok=True)
if __name__=="__main__": main()
