OUT=os.path.join(HOME,"wave4-results-follow-needle"); os.makedirs(OUT,exist_ok=True)
jf=open(OUT+'/results_a.jsonl','w')
def emit(row):
    jf.write(json.dumps(row)+'\n'); jf.flush()
    print('[%s] %s'%(time.strftime('%H:%M:%S'),str(row)[:700]),flush=True)
emit({'phase':'vram_baseline','vram':vram(),'code':CODE})
ok=tok_start(); emit({'phase':'tok_server_up','ok':ok})
if not ok:
    jf.close(); print('NEEDLE_A DONE (tok server failed)',flush=True); _stop=True; raise SystemExit
tok_init()
emit({'phase':'tok_counts','sent_tok':SENT_TOK,'q_tok':Q_TOK,'needle_tok':NEEDLE_TOK})
PROMPTS={}
# prebuild all prompts while token server is up
ctl_prompt, ctl_ptok = build_prompt(500, 0.5)
PROMPTS['control']=ctl_prompt
cells=[]
for ctk in ('f16','q8_0','q4_0'):
    for depth in (0.10,0.50,0.90):
        p,pt = build_prompt(16384-256, depth)
        cells.append((f'c16384_{ctk}_d{int(depth*100)}',16384,depth,ctk,p,pt))
        emit({'phase':'prebuilt','tag':cells[-1][0],'prompt_tokens_llama':pt})
tok_stop()
emit({'phase':'vram_after_tok','vram':vram()})
# control via needle_cell-like inline (prompt prebuilt)
def run_cell(tag, ctx, depth, ctk, prompt, ptok):
    prefix=prompt.split(NEEDLE)[0]
    # depth token pct unavailable post-tok-stop; nominal only
    rc, gen, raw, secs = run_cli(prompt, ctx, ctk)
    passed = CODE in gen
    emit({'phase':'needle','tag':tag,'ctx':ctx,'depth_nominal_pct':int(depth*100),'kv':ctk,'rc':rc,
          'prompt_tokens_llama':ptok,'gen':gen[:200],'pass':passed,'secs':secs,
          'raw_tail': raw[-300:] if (rc!=0 or not passed) else ''})
    return passed
ctl=run_cell('control_500',2048,0.5,'f16',ctl_prompt,ctl_ptok)
if not ctl:
    emit({'phase':'CONTROL_FAILED_STOP'})
    jf.close(); print('NEEDLE_A DONE (control failed)',flush=True); _stop=True; raise SystemExit
for tag,ctx,depth,ctk,p,pt in cells:
    run_cell(tag,ctx,depth,ctk,p,pt)
emit({'phase':'vram_after','vram':vram()})
jf.close(); print('NEEDLE_A DONE',flush=True); _stop=True
