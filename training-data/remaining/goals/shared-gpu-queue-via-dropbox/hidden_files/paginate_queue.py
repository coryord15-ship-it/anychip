import subprocess, json, sys
token=None
all_names=[]
page=0
while True:
    page+=1
    params={"q":"'1R2OsVVP54dc0ly_LRmHqWIvN941xlyOG' in parents","pageSize":100,"fields":"files(name),nextPageToken"}
    if token:
        params["pageToken"]=token
    out=subprocess.check_output(["/opt/hatch/bin/hatch_gws_cli","drive","files","list","--params",json.dumps(params)], text=True)
    # strip possible external wrapper? CLI outputs pure json
    data=json.loads(out)
    if "error" in data:
        print("ERROR", data); sys.exit(1)
    names=[f["name"] for f in data.get("files",[])]
    all_names.extend(names)
    print(f"page {page}: {len(names)} files, first={names[0] if names else None}, last={names[-1] if names else None}")
    token=data.get("nextPageToken")
    if not token:
        break
    if page>30:
        print("too many pages"); break
print(f"TOTAL {len(all_names)}")
targets=[n for n in all_names if any(n.startswith(p+"-") for p in ["808","809","810","811","812","813","814","815","816","817"])]
print("TARGETS_808_817:", targets)
with open("~/workspace/goals/shared-gpu-queue-via-dropbox/hidden_files/queue-names-2026-10-18-0029.txt","w") as f:
    f.write("\n".join(all_names))
