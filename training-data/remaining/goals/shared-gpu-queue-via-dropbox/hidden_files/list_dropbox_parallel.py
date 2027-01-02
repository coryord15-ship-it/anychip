import subprocess, json, sys
from concurrent.futures import ThreadPoolExecutor

CLI="/opt/hatch/bin/hatch_gws_cli"
ROOT="1bhc7D_OUIrTOTynxebdTyQKL2nVToQAM"

def list_children(folder_id):
    files=[]; token=None
    while True:
        params={"q": f"'{folder_id}' in parents", "pageSize": 100, "fields": "files(id,name,mimeType,size),nextPageToken"}
        if token: params["pageToken"]=token
        out=subprocess.run([CLI,"drive","files","list","--params", json.dumps(params)], capture_output=True, text=True)
        if out.returncode!=0:
            raise RuntimeError(f"list {folder_id} failed: {out.stdout} {out.stderr}")
        data=json.loads(out.stdout)
        files.extend(data.get("files",[]))
        token=data.get("nextPageToken")
        if not token: break
    return files

top_level=[]
all_files=[]
folder_count=0
total_size=0
level=[(ROOT,"")]
with ThreadPoolExecutor(max_workers=10) as ex:
    while level:
        results=list(ex.map(lambda fp: list_children(fp[0]), level))
        next_level=[]
        for (fid,path), children in zip(level, results):
            for c in children:
                is_folder=c.get("mimeType")=="application/vnd.google-apps.folder"
                if path=="":
                    top_level.append(c["name"]+("/" if is_folder else ""))
                if is_folder:
                    folder_count+=1
                    next_level.append((c["id"], f"{path}/{c['name']}" if path else c["name"]))
                else:
                    size=int(c.get("size",0)) if c.get("size") else 0
                    total_size+=size
                    all_files.append({"name":c["name"],"path":f"{path}/{c['name']}" if path else c["name"],"size":size})
        level=next_level
        print(f"level done: files={len(all_files)} folders={folder_count}", file=sys.stderr, flush=True)

result={"file_count":len(all_files),"folder_count":folder_count,"total_size_bytes":total_size,"top_level":sorted(top_level),"files":all_files}
with open("~/workspace/goals/shared-gpu-queue-via-dropbox/hidden_files/dropbox_listing_2026-10-17.json","w") as f:
    json.dump(result,f,indent=2)
print(json.dumps({k:result[k] for k in ("file_count","folder_count","total_size_bytes","top_level")}, indent=2))
