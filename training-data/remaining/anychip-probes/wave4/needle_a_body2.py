OUT=os.path.join(HOME,"wave4-results-follow-needle"); os.makedirs(OUT,exist_ok=True)
jf=open(OUT+'/results_a.jsonl','w')
def emit(row):
    jf.write(json.dumps(row)+'\n'); jf.flush()
    print('[%s] %s'%(time.strftime('%H:%M:%S'),str(row)[:700]),flush=True)
emit({'phase':'vram_baseline','vram':vram(),'code':CODE,'sent_tok':SENT_TOK,'q_tok':Q_TOK,'needle_tok':NEEDLE_TOK})
ctl=needle_cell(emit,'control_500',2048,0.5,'f16',500)
if not ctl:
    emit({'phase':'CONTROL_FAILED_STOP'})
    jf.close(); print('NEEDLE_A DONE (control failed)',flush=True); _stop=True; raise SystemExit
for ctk in ('f16','q8_0','q4_0'):
    for depth in (0.10,0.50,0.90):
        needle_cell(emit,f'c16384_{ctk}_d{int(depth*100)}',16384,depth,ctk,16384-256)
emit({'phase':'vram_after','vram':vram()})
jf.close(); print('NEEDLE_A DONE',flush=True); _stop=True
