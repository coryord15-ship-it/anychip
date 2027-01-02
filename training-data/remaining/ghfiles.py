import subprocess,json,sys
def call(p):
 args={'owner':'Bndrwe','repo':'bob','path':p}
 x=subprocess.run(['/opt/hatch/bin/github','call-read-tool','--name','get_file_contents','--arguments-json',json.dumps(args)],capture_output=True,text=True)
 d=json.loads(x.stdout)
 print('\n===',p)
 for c in d['result']['content']:
  t=c.get('text','')
  # dir JSON simplify
  try:
   j=json.loads(t)
   if isinstance(j,list): print([(i['type'],i['path'],i.get('size')) for i in j]); continue
  except: pass
  print(c if not t else t[:16000])
for p in sys.argv[1:]: call(p)
