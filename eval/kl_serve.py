"""Teacher-forced comparison, stock vs the control vector, through the Strata engine's --serve line protocol.
Engine run with --deterministic (missed experts computed on the GPU, the same answer every run).
For every prefix ids[:p] of each text the engine is asked for one token with logprobs=20, once with the vector off
(cvec=0) and once on (cvec=1), in the same engine process (a loaded-but-off vector is the stock engine, bitwise).
Measures: same top-1 token, and KL(stock || vector) over the stock model's top-20 tokens (a token missing from the
vector's top 20 gets that list's lowest log-probability, an upper bound of its probability).
The server must be stopped (the engine needs the GPU).
    python kl_serve.py CONFIG.json VECTOR.gguf FIRST LAST IDS_DIR OUT.json [STRIDE]
CONFIG.json is a Strata run config (exe, cwd, args, env, lib_dirs), without a control vector in its args.
ARMS=0,1 (default) compares stock with the vector; ARMS=0,0 measures the noise floor (stock twice)."""
import json, os, subprocess, sys, time
import numpy as np
TEXTS = ["code", "doc", "zh", "chat"]
ARMS = [int(x) for x in os.environ.get("ARMS", "0,1").split(",")]
DROP_PAIRS = {"--conversation-spill-dir", "--conversation-spill-mib", "--control-vector-scaled",
              "--control-vector-layer-range", "--cvec-mode"}
DROP_FLAGS = {"--conversation-spill-persist", "--batch-mtp"}

def args_of(cfg):
    a, out, i = cfg["args"], [], 0
    while i < len(a):
        if a[i] in DROP_PAIRS: i += 2; continue
        if a[i] in DROP_FLAGS: i += 1; continue
        out.append(a[i]); i += 1
    return out

def main(cfgp, vec, first, last, ids_dir, outp, stride="1"):
    cfg = json.load(open(cfgp)); stride = int(stride)
    env = dict(os.environ, **cfg.get("env", {}))
    env["LD_LIBRARY_PATH"] = os.pathsep.join(cfg.get("lib_dirs", []) + [env.get("LD_LIBRARY_PATH", "")])
    cmd = [cfg["exe"], "--serve", *args_of(cfg), "--control-vector-scaled", os.path.abspath(vec) + ":1.0",
           "--control-vector-layer-range", first, last, "--cvec-mode", "project", "--deterministic"]
    p = subprocess.Popen(cmd, cwd=cfg["cwd"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(outp + ".engine.log", "w"),
                         text=True, env=env, bufsize=1)
    for line in p.stdout:
        if line.startswith("READY"): break
    def ask(ids, cvec):
        p.stdin.write(f"GEN 1 temperature=0 logprobs=20 cvec={cvec} {','.join(map(str, ids))}\n"); p.stdin.flush()
        tok, lp = None, None
        for line in p.stdout:
            if line.startswith("T "): tok = int(line.split()[1])
            elif line.startswith("LP "):
                parts = line.split()[2:]
                lp = {int(k): float(v) for k, v in (x.split(":") for x in parts)}
                if tok is not None and tok not in lp: lp[tok] = float(line.split()[1])
            elif line.startswith("DONE") or line.startswith("ERR"):
                if line.startswith("ERR"): raise RuntimeError(line)
                break
        return tok, lp
    res = {}
    for name in TEXTS:
        ids = [int(x) for x in open(f"{ids_dir}/{name}.ids").read().replace(",", " ").split()]
        pos = list(range(8, len(ids), stride))
        arms = {}
        for k, cvec in enumerate(ARMS):   # ARMS=0,0 measures the engine's own run-to-run noise
            t0 = time.time(); arms[k] = [ask(ids[:q], cvec) for q in pos]
            print(f"{name} arm {k} cvec={cvec} {len(pos)} positions {time.time()-t0:.0f}s", flush=True)
        same, kls, nll = 0, [], {0: [], 1: []}
        for j, q in enumerate(pos):
            (ta, a), (tb, b) = arms[0][j], arms[1][j]
            same += ta == tb
            fb = min(b.values())
            pa = np.array([np.exp(v) for v in a.values()])
            kls.append(float(sum(np.exp(v) * (v - b.get(k, fb)) for k, v in a.items())))
            for c, d in ((0, a), (1, b)):
                if ids[q] in d: nll[c].append(-d[ids[q]])
        res[name] = {"positions": len(pos), "same_top1": same / len(pos), "kl_mean": float(np.mean(kls)),
                     "kl_median": float(np.median(kls)), "kl_p99": float(np.percentile(kls, 99)), "kl_max": float(np.max(kls))}
        print(name, res[name], flush=True)
    allk = sum(r["positions"] for r in res.values())
    res["all"] = {"positions": allk, "same_top1": sum(r["same_top1"] * r["positions"] for r in res.values()) / allk,
                  "kl_mean": sum(r["kl_mean"] * r["positions"] for r in res.values()) / allk}
    json.dump(res, open(outp, "w"), indent=1)
    print("all", res["all"])
    p.stdin.close(); p.terminate(); p.wait(timeout=120)

if __name__ == "__main__":
    main(*sys.argv[1:])
