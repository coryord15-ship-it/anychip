import subprocess,json,sys,base64
LOG=[]
def call(name,args):
 LOG.append((name,args))
 r=subprocess.run(['/opt/hatch/bin/github','call-read-tool','--name',name,'--arguments-json',json.dumps(args)],capture_output=True,text=True)
 try:
  d=json.loads(r.stdout)
 except: return {'err':r.stdout[:500]+r.stderr[:500]}
 return d
def texts(d):
 try: return [c.get('text','') for c in d['result']['content']]
 except: return [json.dumps(d)[:2000]]
def get(o,r,p='/'):
 d=call('get_file_contents',{'owner':o,'repo':r,'path':p}); ts=texts(d)
 return ts
def listing(o,r,p='/'):
 ts=get(o,r,p)
 for t in ts:
  try:
   x=json.loads(t)
   if isinstance(x,list): return x
  except: pass
 return []
repos=[("Bndrwe","bob"),("Bndrwe","andrewframes"),("Amir-BK","FangEngine"),("SamG-Coder","RattleSnake"),("avias8","rpui"),("IndyWH","music-box-tracker")]
out={}
for o,r in repos:
 root=listing(o,r)
 tree={}
 def walk(p,depth):
  items=listing(o,r,p) if p!='/' else root
  tree[p]=[(i['type'],i['path'],i.get('size',0)) for i in items]
  if depth<2:
   for i in items:
    if i['type']=='dir': walk(i['path'],depth+1)
 walk('/',0)
 commits=texts(call('list_commits',{'owner':o,'repo':r,'perPage':10}))
 out[f"{o}/{r}"]={'tree':tree,'commits':commits}
 print(o,r,'dirs',len(tree),'files',sum(len(v) for v in tree.values()))
open('~/workspace/ghvet.json','w').write(json.dumps({'data':out,'log':LOG},indent=1))
print('requests',len(LOG))
