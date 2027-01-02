OUT=os.path.join(HOME,"wave4-results-follow-needle"); os.makedirs(OUT,exist_ok=True)
jf=open(OUT+'/results_b.jsonl','w')
def emit(row):
    jf.write(json.dumps(row)+'\n'); jf.flush()
    print('[%s] %s'%(time.strftime('%H:%M:%S'),str(row)[:700]),flush=True)
emit({'phase':'vram_baseline','vram':vram(),'code':CODE})
ok=tok_start(); emit({'phase':'tok_server_up','ok':ok})
if not ok:
    jf.close(); print('NEEDLE_B DONE (tok server failed)',flush=True); _stop=True; raise SystemExit
tok_init()
cells=[]
for ctk in ('f16','q8_0','q4_0'):
    for depth in (0.10,0.50,0.90):
        p,pt = build_prompt(32768-256, depth)
        cells.append((f'c32768_{ctk}_d{int(depth*100)}',32768,depth,ctk,p,pt))
        emit({'phase':'prebuilt','tag':cells[-1][0],'prompt_tokens_llama':pt})
tok_stop()
emit({'phase':'vram_after_tok','vram':vram()})
for tag,ctx,depth,ctk,prompt,ptok in cells:
    rc, gen, raw, secs = run_cli(prompt, ctx, ctk)
    passed = CODE in gen
    emit({'phase':'needle','tag':tag,'ctx':ctx,'depth_nominal_pct':int(depth*100),'kv':ctk,'rc':rc,
          'prompt_tokens_llama':ptok,'gen':gen[:200],'pass':passed,'secs':secs,
          'raw_tail': raw[-300:] if (rc!=0 or not passed) else ''})
emit({'phase':'vram_after','vram':vram()})
jf.close(); print('NEEDLE_B DONE',flush=True); _stop=True
