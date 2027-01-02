import subprocess, os, json, sqlite3

OUT="~/champion-profile"
BIN="~/src/llama.cpp/build-hip-mgr/bin"
MODEL="~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
ENV=dict(os.environ); ENV["HIP_VISIBLE_DEVICES"]="0"; ENV["TENSILE_AUTO_GSU_ALGO"]="1"; ENV["HF_HUB_OFFLINE"]="1"
def log(m): print(m, flush=True)

log("=== rocprof db aggregation (fixed) ===")
con=sqlite3.connect(f"{OUT}/rocprof/champ_results.db"); cur=con.cursor()
tabs=[r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")]
kd=[t for t in tabs if "kernel_dispatch" in t][0]
ks=[t for t in tabs if "kernel_symbol" in t][0]
mc=[t for t in tabs if "memory_copy" in t][0]
n,tot=cur.execute(f"SELECT COUNT(*), SUM(end-start) FROM {kd}").fetchone()
log(f"KERNELS rows={n} total_ms={tot/1e6:.1f} per_token_ms={tot/1e6/128:.3f}")
for nm,cnt,tt in cur.execute(f"SELECT s.kernel_name, COUNT(*), SUM(d.end-d.start) FROM {kd} d JOIN {ks} s ON d.kernel_id=s.id GROUP BY 1 ORDER BY 3 DESC LIMIT 14"):
    log(f"  K {str(nm)[:80]} n={cnt} tot_ms={tt/1e6:.1f} per_tok_ms={tt/1e6/128:.3f}")
n2,tot2,bytes2=cur.execute(f"SELECT COUNT(*), SUM(end-start), SUM(size) FROM {mc}").fetchone()
log(f"MEMCOPY rows={n2} total_ms={(tot2 or 0)/1e6:.2f} per_token_ms={(tot2 or 0)/1e6/128:.3f} bytes={bytes2} bytes_per_tok={(bytes2 or 0)/128:.0f}")
for sz,cnt,tt in cur.execute(f"SELECT size, COUNT(*), SUM(end-start) FROM {mc} GROUP BY 1 ORDER BY 2 DESC LIMIT 8"):
    log(f"  C size={sz} n={cnt} tot_ms={tt/1e6:.2f}")
con.close()

def bench(moe, reps, tag):
    outf=f"{OUT}/cbench-{tag}.jsonl"; errf=f"{OUT}/cbench-{tag}.err"
    cmd=f"{BIN}/llama-bench -m {MODEL} -ngl 99 -ncmoe {moe} -ctk q8_0 -ctv q8_0 -p 512 -n 128 -r {reps} -o jsonl > {outf} 2> {errf}"
    r=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=1800, env=ENV)
    tg=None
    try:
        for line in open(outf):
            d=json.loads(line)
            if d.get("n_gen",0)>0: tg=d["avg_ts"]
    except Exception as e: log(f"parse err {tag}: {e}")
    log(f"CBENCH {tag} moe={moe} rc={r.returncode} tg128={tg}")
    return tg

log("=== curve probes, warm, -p 512 (probes labeled) ===")
res={}
for moe,tag in [(20,"m20"),(24,"m24"),(28,"m28"),(32,"m32"),(20,"m20b")]:
    res[tag]=bench(moe,3,tag)
log("CURVE "+json.dumps(res))
open(f"{OUT}/summary4.json","w").write(json.dumps({"curve":res}, indent=1))
log("[done] champion-dbagg")
print("HOLD", flush=True); time.sleep(20)
