import subprocess, json, time, sys

def call(name, args):
    cmd=["/opt/hatch/bin/dropbox","call-tool","--name",name,"--arguments-json",json.dumps(args)]
    r=subprocess.run(cmd, capture_output=True, text=True)
    try:
        outer=json.loads(r.stdout)
    except Exception as e:
        print(f"PARSE FAIL {name}: {r.stdout[:500]} {r.stderr[:500]}")
        raise
    return outer

def inner(outer):
    # result.content[0].text is json string
    try:
        txt=outer["result"]["content"][0]["text"]
        return json.loads(txt)
    except Exception:
        return outer

for n in [115,116,117,118,119,120,121]:
    src=f"/Shadowpixel/pc-worker/hold-20261029/JOB-{n}.json"
    dst=f"/Shadowpixel/pc-worker/in/JOB-{n}.json"
    print(f"=== JOB-{n} move {src} -> {dst}", flush=True)
    outer=call("move", {"entries":[{"source_path":src,"destination_path":dst}]})
    print(json.dumps(outer)[:2000], flush=True)
    data=inner(outer)
    print("inner:", json.dumps(data)[:2000], flush=True)
    # Check if async: look for operation_id / status in_progress anywhere
    op=None
    status=None
    # structuredContent may hold it
    sc=outer.get("result",{}).get("structuredContent") or {}
    print("structured:", json.dumps(sc)[:2000], flush=True)
    # Search recursively for operation_id
    def find(d, key):
        if isinstance(d, dict):
            if key in d:
                return d[key]
            for v in d.values():
                r=find(v,key)
                if r is not None:
                    return r
        elif isinstance(d, list):
            for v in d:
                r=find(v,key)
                if r is not None:
                    return r
        return None
    op=find(outer,"operation_id")
    status=find(outer,"status")
    print(f"op={op} status={status}", flush=True)
    if op:
        for attempt in range(20):
            time.sleep(2)
            outer2=call("check_job_status", {"operation_id":op, "wait_ms":5000})
            data2=inner(outer2)
            print(f" poll {attempt}: {json.dumps(data2)[:2000]}", flush=True)
            st=find(outer2,"status")
            if st=="completed":
                break
            if st is None:
                # maybe completed in structured?
                print(" poll no status, raw:", json.dumps(outer2)[:2000])
                break
        else:
            print(f"TIMEOUT polling JOB-{n}")
            sys.exit(2)
    print(f"DONE JOB-{n}", flush=True)
print("ALL MOVES SUBMITTED/COMPLETED")
