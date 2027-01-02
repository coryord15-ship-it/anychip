import subprocess, os, json, time, sqlite3

OUT="~/champion-profile"
BIN="~/src/llama.cpp/build-hip-mgr/bin"
MODEL="~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
ENV=dict(os.environ); ENV["HIP_VISIBLE_DEVICES"]="0"; ENV["TENSILE_AUTO_GSU_ALGO"]="1"; ENV["HF_HUB_OFFLINE"]="1"
def log(m): print(m, flush=True)

log("=== rocprof db aggregation ===")
db=f"{OUT}/rocprof/champ_results.db"
con=sqlite3.connect(db); cur=con.cursor()
tabs=[r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")]
log("TABLES "+str(tabs)[:400])
for t in tabs:
    cols=[c[1] for c in cur.execute(f"PRAGMA table_info({t})")]
    log(f"TABLE {t} COLS {cols}"[:400])
# kernels table: find duration-capable columns generically
for t in tabs:
    cols=[c[1] for c in cur.execute(f"PRAGMA table_info({t})")]
    low=[c.lower() for c in cols]
    if any("start" in c for c in low) and any("end" in c for c in low):
        si=cols[low.index([c for c in low if "start" in c][0])]; ei=cols[low.index([c for c in low if "end" in c][0])]
        n,tot=cur.execute(f"SELECT COUNT(*), SUM({ei}-{si}) FROM {t}").fetchone()
        log(f"DUR {t}: rows={n} total_ns={tot} per_token_ns={tot/128 if tot else None}")
        namecol=[c for c in cols if "name" in c.lower()]
        if namecol:
            q=f"SELECT {namecol[0]}, COUNT(*), SUM({ei}-{si}) FROM {t} GROUP BY 1 ORDER BY 3 DESC LIMIT 12"
            for nm,cnt,tt in cur.execute(q): log(f"  TOP {str(nm)[:70]} n={cnt} tot_ms={tt/1e6:.1f}")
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

log("=== curve probes, warm, -p 512 conditions (probes labeled) ===")
res={}
for moe,tag in [(20,"m20"),(24,"m24"),(28,"m28"),(32,"m32"),(20,"m20b")]:
    res[tag]=bench(moe,3,tag)
log("CURVE "+json.dumps(res))
open(f"{OUT}/summary4.json","w").write(json.dumps({"curve":res}, indent=1))
log("[done] champion-dbcurve")
print("HOLD", flush=True); time.sleep(20)
