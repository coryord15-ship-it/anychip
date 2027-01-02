import subprocess,json
repos=[("Bndrwe","bob"),("Bndrwe","andrewframes"),("Amir-BK","FangEngine"),("SamG-Coder","RattleSnake"),("avias8","rpui"),("IndyWH","music-box-tracker"),("anthropics","rattle")]
for o,r in repos:
 args={'owner':o,'repo':r,'perPage':5}
 x=subprocess.run(['/opt/hatch/bin/github','call-read-tool','--name','list_commits','--arguments-json',json.dumps(args)],capture_output=True,text=True)
 print('\n',o,r)
 try:
  d=json.loads(x.stdout); print(d['result']['content'][0]['text'][:3000])
 except Exception as e: print(x.stdout[:1000],x.stderr[:500])
