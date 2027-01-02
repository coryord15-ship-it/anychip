import subprocess,json
def get(o,r,p):
 args={'owner':o,'repo':r,'path':p}
 x=subprocess.run(['/opt/hatch/bin/github','call-read-tool','--name','get_file_contents','--arguments-json',json.dumps(args)],capture_output=True,text=True)
 d=json.loads(x.stdout); print('\n',o,r,p)
 for c in d['result']['content']:
  t=c.get('text','')
  try:
   j=json.loads(t)
   if isinstance(j,list): print([(i['type'],i['path'],i.get('size')) for i in j]); continue
  except: pass
  print((c.get('resource',{}).get('text','') or t)[:8000])
for a in [('avias8','rpui','crates'),('IndyWH','music-box-tracker','core'),('SamG-Coder','RattleSnake','engine'),('SamG-Coder','RattleSnake','GPU.md'),('Amir-BK','FangEngine','examples')]: get(*a)
