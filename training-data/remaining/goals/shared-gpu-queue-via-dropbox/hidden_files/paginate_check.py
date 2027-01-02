import subprocess, json, sys
token=None
page=0
found=[]
all_names=[]
while True:
    page+=1
    params={"q":"'1R2OsVVP54dc0ly_LRmHqWIvN941xlyOG' in parents","pageSize":100,"fields":"files(name),nextPageToken"}
    if token:
        params["pageToken"]=token
    result=subprocess.run(["/opt/hatch/bin/hatch_gws_cli","drive","files","list","--params",json.dumps(params)], capture_output=True, text=True)
    if result.returncode!=0:
        print(f"ERROR page {page}: {result.stderr} {result.stdout}")
        sys.exit(1)
    data=json.loads(result.stdout)
    files=data.get("files",[])
    names=[f["name"] for f in files]
    all_names.extend(names)
    print(f"page {page}: {len(names)} files, first={names[0] if names else None}, last={names[-1] if names else None}")
    for n in names:
        if n.startswith(("808-","809-","810-","811-","812-","813-","814-","815-","816-","817-")):
            found.append(n)
    token=data.get("nextPageToken")
    if not token:
        break
    if page>20:
        print("too many pages")
        break
print(f"TOTAL: {len(all_names)}")
print(f"FOUND_808_817: {found}")
