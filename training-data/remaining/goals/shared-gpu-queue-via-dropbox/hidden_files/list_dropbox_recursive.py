import subprocess, json, sys
from collections import deque

CLI="/opt/hatch/bin/hatch_gws_cli"
ROOT="1bhc7D_OUIrTOTynxebdTyQKL2nVToQAM"

def list_children(folder_id):
    files=[]
    token=None
    while True:
        params={"q": f"'{folder_id}' in parents", "pageSize": 100, "fields": "files(id,name,mimeType,size),nextPageToken"}
        if token:
            params["pageToken"]=token
        out=subprocess.run([CLI,"drive","files","list","--params", json.dumps(params)], capture_output=True, text=True)
        if out.returncode!=0:
            print(f"ERROR listing {folder_id}: {out.stdout} {out.stderr}", file=sys.stderr)
            raise SystemExit(1)
        data=json.loads(out.stdout)
        files.extend(data.get("files",[]))
        token=data.get("nextPageToken")
        if not token:
            break
    return files

queue=deque([(ROOT, "")])
all_files=[]
top_level=[]
total_size=0
folder_count=0
while queue:
    fid, path = queue.popleft()
    children=list_children(fid)
    for c in children:
        is_folder = c.get("mimeType")=="application/vnd.google-apps.folder"
        if path=="":
            top_level.append(c["name"] + ("/" if is_folder else ""))
        if is_folder:
            folder_count+=1
            queue.append((c["id"], f"{path}/{c['name']}" if path else c["name"]))
        else:
            size=int(c.get("size",0)) if c.get("size") else 0
            total_size+=size
            all_files.append({"name": c["name"], "path": f"{path}/{c['name']}" if path else c["name"], "size": size, "mimeType": c.get("mimeType"), "id": c["id"]})

print(json.dumps({"file_count": len(all_files), "folder_count": folder_count, "total_size_bytes": total_size, "top_level": sorted(top_level), "files": all_files}, indent=2))
