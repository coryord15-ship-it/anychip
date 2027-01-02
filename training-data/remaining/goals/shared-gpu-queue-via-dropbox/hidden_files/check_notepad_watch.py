import subprocess, json, sys
token=None
found=[]
total=0
page=0
while True:
    page+=1
    params={"q":"'1R2OsVVP54dc0ly_LRmHqWIvN941xlyOG' in parents","pageSize":100,"fields":"files(name),nextPageToken"}
    if token:
        params["pageToken"]=token
    out=subprocess.check_output(["/opt/hatch/bin/hatch_gws_cli","drive","files","list","--params",json.dumps(params)], text=True)
    data=json.loads(out)
    files=data.get("files",[])
    total+=len(files)
    for f in files:
        name=f.get("name","")
        if any(name.startswith(f"{n}-") for n in range(808,818)):
            found.append(name)
    print(f"page {page}: {len(files)} files, total {total}, found so far {found}")
    token=data.get("nextPageToken")
    if not token:
        break
    if page>50:
        print("too many pages"); sys.exit(2)
print("TOTAL",total)
print("FOUND",found)
