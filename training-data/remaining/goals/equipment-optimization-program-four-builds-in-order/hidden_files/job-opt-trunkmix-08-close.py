#!/usr/bin/env python3
import json, os, subprocess, time
os.nice(10)
def out(s=""): print(s, flush=True)
os.system("pkill -9 -f llama-cli; pkill -9 -f llama-bench; pkill -9 -f llama-server; sleep 2")
r=subprocess.run("pgrep -a -f llama- || echo NO_LLAMA_PROCESSES", shell=True, capture_output=True, text=True)
out(r.stdout.strip())
def flip(path,i,state,note):
    d=json.load(open(path)); d["items"][i]["state"]=state; d["items"][i]["note"]=note
    d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d,open(path,"w"),indent=1)
flip("~/joe-link/opt-trunkmix-phases.json",4,"done","VERDICT: STOCK CHAMPION WINS and stays standing. Trunkmix at exact champion flags (moe20, -c 131072, KV q8_0) FAILED TO LOAD - OOM, needs 18,743 MiB GPU buffer vs 16,304 MiB on the 9070 XT. At its minimum feasible moe28: bench tg128 29.64 vs stock 44.72 (champion) / 39.73 (stock@moe28 matched); cli Generation 12.1-16.4 vs stock 44.4. Fresh agreement (Lane 4 method) trunkmix 0.717 vs stock 0.928 same session/flags. No standing-config file changed: no Q-tip launch script exists on the Linux box and the Windows LM Studio config on win-c is mounted read-only - stock Q4_K_M at moe20 remains Q-tip's config by default. Q-tip left DOWN.")
flip("~/joe-link/opt-trunkmix-phases.json",5,"done","Record: record-build3-trunkmix-trial.md in the equipment-optimization-program goal hidden_files. Jobs opt-trunkmix-01..08. Network watch: zero non-loopback destinations on every run.")
flip("~/joe-link/opt-plan-phases.json",3,"done","Build 3 TRUNKMIX TRIAL COMPLETE: stock champion wins - trunkmix OOMs at champion placement (18,743 MiB needed vs 16,304 MiB), slower at its feasible moe28 (bench tg128 29.64 vs 44.72), agreement 0.717 vs stock 0.928. Stock stays Q-tip's standing config; nothing changed, Q-tip left down. Record: record-build3-trunkmix-trial.md.")
out("JOB08 DONE")
