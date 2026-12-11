"""Lab08: six fixed block-1 continuations of the audited Lab07 epoch-1 runs."""
import argparse,copy,gc,gzip,hashlib,json,math,os,random,shutil,statistics,time,zipfile,csv,contextlib
from pathlib import Path
import lab07_parent as P
FROZEN=json.loads((Path(__file__).parent/'frozen_parent.json').read_text())
CONFIG=dict(study='banking77_continuation_v1',parent_study=FROZEN['parent_study_sha256'],
 block=1,methods=['random','lexical','semantic'],optimizer_seeds=[17,42],
 initial_epoch=1,final_epoch=4,saved_epochs=[2,4],development_epochs=[1,2,4],
 epoch_shuffle_rule='optimizer_seed + 1000003 * (epoch - 1)',
 primary='fixed epoch-4 probe macro accuracy; epoch-1 comparison descriptive',
 checkpoint_selection='fixed epoch 4, no best-development checkpoint substitution',
 status='adaptive exploratory training-duration diagnostic; one selection block',
 additional_updates_per_fit=231,total_updates_per_fit=308,
 output_archive='banking77_continuation_results.zip')

def say(*x):print(*x,flush=True)
def filehash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cfg_hash():
 return P.digest(dict(config=CONFIG,runner_sha256=filehash(__file__),parent_runner_sha256=filehash(P.__file__),frozen=FROZEN))
def read(p):return json.loads(Path(p).read_text())
def atomic_copy(source,dest):
 dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
 tmp=dest.with_name(dest.name+'.tmp');shutil.copyfile(source,tmp);os.replace(tmp,dest)
def run_ids():return [f'b1_{m}_s{s}' for m in CONFIG['methods'] for s in CONFIG['optimizer_seeds']]

def check_parent(parent):
 parent=Path(parent)
 for name,expected in FROZEN['required_files'].items():
  path=parent/name
  assert path.is_file(),f'Missing parent file: {path}'
  assert filehash(path)==expected,f'Parent file differs from audited archive: {name}. Stop; do not overwrite it.'
 prep=read(parent/'prepared.json');assert prep['study_sha256']==FROZEN['parent_study_sha256']
 assert hashlib.sha256(Path(P.__file__).read_bytes()).hexdigest()==prep['code_sha256']
 ds=read(parent/'data.json');plans=read(parent/'manifests.json');enc=P.load_encoded(parent)
 assert P.digest(ds)==prep['data_split_sha256'] and P.digest(plans)==prep['manifests_sha256'] and P.digest(enc)==prep['encoded_sha256']
 assert len(ds['probe'])==2246 and len(ds['development'])==385
 selected={p['id']:p for p in plans if p['block']==1};assert len(selected)==3
 for plan in selected.values():
  assert len(plan['indices'])==1232 and plan['target_tokens']==11104
  assert plan['row_ids']==[P.row_id(ds['reference'][i]) for i in plan['indices']]
  assert not set(plan['row_ids'])&{P.row_id(r) for r in ds['development']+ds['probe']}
 for run in run_ids():
  r=read(parent/'runs'/run/'result.json');t=r['training']
  assert r['block']==1 and t['successful_updates']==t['next_update']==77 and t['skipped_updates']==0
  assert r['identity']['study_sha256']==prep['study_sha256']
 say('PARENT AUDIT PASS: all 41 frozen files match the audited upload; six epoch-1 checkpoints selected.')
 return prep,ds,selected,enc

def prepare(parent,out):
 torch,*_=P.imports()
 prep,ds,plans,enc=check_parent(parent);out=Path(out);out.mkdir(parents=True,exist_ok=True)
 assert P.versions()==prep['versions'],'Software/Python differs from Lab07. Stop and send this error; no silent mixed-environment continuation.'
 env=P.gpu_identity(prep);assert env==FROZEN['gpu_identity'],'GPU/CUDA fingerprint differs from the audited Lab07 run.'
 record=dict(config=CONFIG,continuation_sha256=cfg_hash(),parent_gpu_identity=env,
  parent_archive_sha256=FROZEN['parent_archive_sha256'],versions=P.versions(),
  frozen_parent_files=FROZEN['required_files'],code_sha256=filehash(__file__),parent_code_sha256=filehash(P.__file__))
 lock=out/'study.json'
 if lock.exists():assert read(lock)==record,'Existing continuation folder belongs to another code/config/environment version.'
 else:P.atomic_json(lock,record)
 # Snapshots permit independent analysis without rereading the parent Drive folder.
 for name in ['data.json','manifests.json','prepared.json']:
  atomic_copy(Path(parent)/name,out/'parent_metadata'/name)
 for run in run_ids():
  for name in ['result.json','training_metrics.json']:
   atomic_copy(Path(parent)/'runs'/run/name,out/'parent_metadata'/'runs'/run/name)
  atomic_copy(Path(parent)/'runs'/run/'probe_constrained.jsonl',out/'parent_metadata'/'runs'/run/'probe_constrained.jsonl')
 say('READY: parent files remain read-only. Continuation output:',out)
 return record,ds,plans,enc

def load_checkpoint(path):
 # Caller verifies fixed SHA-256 for parent checkpoints before this trusted pickle load.
 import torch
 return torch.load(path,map_location='cpu',weights_only=False)

def parent_state(parent,run):
 path=Path(parent)/'runs'/run/'training_state.pt'
 assert filehash(path)==FROZEN['required_files'][f'runs/{run}/training_state.pt']
 state=load_checkpoint(path)
 result=read(Path(parent)/'runs'/run/'result.json')
 assert state['identity']==result['identity'] and state['stats']==result['training']
 from safetensors.torch import load_file
 separate=load_file(Path(parent)/'runs'/run/'adapter/adapter_model.safetensors')
 assert set(separate)==set(state['adapter'])
 import torch
 assert all(torch.equal(separate[k],state['adapter'][k]) for k in separate),'Parent checkpoint adapter disagrees with standalone adapter.'
 assert state['stats']['next_update']==77
 return state

def identity(study,run):
 return dict(continuation_sha256=study['continuation_sha256'],parent_study_sha256=FROZEN['parent_study_sha256'],
  run=run,parent_checkpoint_sha256=FROZEN['required_files'][f'runs/{run}/training_state.pt'],environment=study['parent_gpu_identity']['environment'])

def set_state(model,state):
 from peft import set_peft_model_state_dict
 set_peft_model_state_dict(model,state['adapter'])

def extend_state(state,rid):
 state=copy.deepcopy(state)
 state['parent_identity']=state['identity'];state['identity']=rid
 state['stats']['per_epoch']={'1':dict(successful_updates=state['stats']['successful_updates'],seen_tokens=state['stats']['seen_tokens'],
  target_tokens=state['stats']['target_tokens'],padded_positions=state['stats']['padded_positions'],weighted_loss=state['stats']['weighted_loss'])}
 state['initial_training_seconds']=state['stats']['training_seconds']
 state['initial_padded_positions']=state['stats']['padded_positions']
 return state

def current_state(parent,out,run,rid):
 path=Path(out)/'runs'/run/'training_state.pt'
 if path.exists():
  state=load_checkpoint(path);assert state['identity']==rid
  assert state['parent_identity']==read(Path(parent)/'runs'/run/'result.json')['identity']
  return state
 return extend_state(parent_state(parent,run),rid)

def train_until(model,tok,data,seed,folder,rid,state,target_epoch,stop_after_updates=None):
 """Resume true AdamW/scaler/RNG state. Epoch 1 is already complete; global counter never resets."""
 import torch
 from peft import get_peft_model_state_dict
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
 assert state['identity']==rid,'Continuation checkpoint identity mismatch.'
 device=next(model.parameters()).device;cuda=device.type=='cuda'
 params=[p for p in model.parameters() if p.requires_grad]
 set_state(model,state)
 opt=torch.optim.AdamW(params,lr=P.CFG['learning_rate'],weight_decay=P.CFG['weight_decay'],
  betas=tuple(P.CFG['adam_betas']),eps=P.CFG['adam_epsilon'])
 opt.load_state_dict(state['optimizer'])
 for group in opt.param_groups:
  assert group['lr']==P.CFG['learning_rate'] and group['weight_decay']==P.CFG['weight_decay']
 for value in opt.state.values():
  for key,tensor in value.items():
   if torch.is_tensor(tensor) and key!='step':value[key]=tensor.to(device)
 scaler=torch.amp.GradScaler('cuda',enabled=cuda);scaler.load_state_dict(state['scaler'])
 P.restore_rng(state['rng']);stats=copy.deepcopy(state['stats'])
 effective=P.CFG['micro_batch']*P.CFG['accumulation'];per_epoch=math.ceil(len(data)/effective)
 # Real study has 77 updates/epoch. CPU tests exercise the same loop with a tiny fixture.
 target=target_epoch*per_epoch;start=stats['next_update']
 assert stats['successful_updates']==start and stats['skipped_updates']==0 and start<=target
 end=min(target,start+stop_after_updates) if stop_after_updates is not None else target
 if cuda:torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
 tick=time.perf_counter();model.config.use_cache=False;model.train()
 initial_seconds=state['initial_training_seconds']
 def save():
  nonlocal tick
  if cuda:torch.cuda.synchronize()
  now=time.perf_counter();stats['training_seconds']+=now-tick
  stats['peak_gpu_gib']=max(stats['peak_gpu_gib'],torch.cuda.max_memory_allocated()/1024**3 if cuda else 0.)
  snapshot=dict(identity=rid,parent_identity=state['parent_identity'],
   adapter={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()},
   optimizer=opt.state_dict(),scaler=scaler.state_dict(),stats=stats,rng=P.rng_state(),
   initial_training_seconds=initial_seconds,initial_padded_positions=state['initial_padded_positions'])
  P.torch_atomic(folder/'training_state.pt',snapshot);tick=time.perf_counter()
 for step in range(start,end):
  epoch=step//per_epoch+1;offset=step%per_epoch
  order=list(range(len(data)));random.Random(seed+1000003*(epoch-1)).shuffle(order)
  group=[data[i] for i in order[offset*effective:(offset+1)*effective]]
  total_targets=sum(x['target_tokens'] for x in group);opt.zero_grad(set_to_none=True)
  ep=stats['per_epoch'].setdefault(str(epoch),dict(successful_updates=0,seen_tokens=0,target_tokens=0,padded_positions=0,weighted_loss=0.))
  for begin in range(0,len(group),P.CFG['micro_batch']):
   micro=group[begin:begin+P.CFG['micro_batch']];batch=P.collate(micro,tok.pad_token_id,device)
   targets=int((batch['labels'][:,1:]!=-100).sum());assert targets==sum(x['target_tokens'] for x in micro)
   with (torch.autocast(device_type='cuda',dtype=torch.float16) if cuda else contextlib.nullcontext()):
    loss=model(**batch,use_cache=False).loss
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss; stop.')
   scaler.scale(loss*(targets/total_targets)).backward()
   for record in [stats,ep]:
    record['weighted_loss']+=float(loss.detach())*targets
    record['seen_tokens']+=sum(x['total_tokens'] for x in micro)
    record['target_tokens']+=targets;record['padded_positions']+=batch['input_ids'].numel()
  scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(params,P.CFG['clip_norm'])
  if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradients; stop.')
  old=scaler.get_scale();scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
  if scaler.get_scale()<old:raise RuntimeError('Skipped update; stop rather than accept an unmatched training run.')
  stats['next_update']=stats['successful_updates']=step+1;ep['successful_updates']+=1
  if (step+1)%10==0 or (step+1)%per_epoch==0 or step+1==end:
   stats['history'].append(dict(global_update=step+1,epoch=epoch,epoch_assistant_loss=ep['weighted_loss']/ep['target_tokens']))
   save();say(folder.name,'epoch',epoch,'global update',step+1,'/',target,'epoch loss',round(ep['weighted_loss']/ep['target_tokens'],4))
 if start==end:save()
 if end==target:
  assert stats['seen_tokens']==target_epoch*sum(x['total_tokens'] for x in data)
  assert stats['target_tokens']==target_epoch*sum(x['target_tokens'] for x in data)
  assert stats['successful_updates']==target
  for epoch in range(1,target_epoch+1):
   assert stats['per_epoch'][str(epoch)]['successful_updates']==per_epoch
  endpoint=folder/f'epoch_{target_epoch}';endpoint.mkdir(exist_ok=True)
  model.save_pretrained(endpoint/'adapter',safe_serialization=True)
  P.atomic_json(endpoint/'training_metrics.json',stats)
  atomic_copy(folder/'training_state.pt',endpoint/'training_state.pt')
 latest=load_checkpoint(folder/'training_state.pt')
 del opt,scaler;gc.collect()
 if cuda:torch.cuda.empty_cache()
 return latest

def endpoint(model,tok,ds,folder,epoch,rid,stats,parent_probe=None,probe=False):
 folder=Path(folder)/f'epoch_{epoch}';folder.mkdir(parents=True,exist_ok=True)
 eid=dict(**rid,epoch=epoch);result=folder/'result.json'
 if result.exists():
  saved=read(result);assert saved['identity']==eid;return saved
 development=P.evaluate(model,tok,ds['development'],ds['system'],ds['labels'],folder,'development_constrained',eid,True)
 result_probe=P.evaluate(model,tok,ds['probe'],ds['system'],ds['labels'],folder,'probe_constrained',eid,True) if probe else parent_probe
 record=dict(identity=eid,epoch=epoch,training=stats,development=development,probe=result_probe,
  probe_origin='new fixed epoch-4 evaluation' if probe else 'copied audited Lab07 epoch-1 score' if parent_probe else 'not evaluated at epoch 2')
 P.atomic_json(result,record);return record

def smoke(parent,out):
 import torch
 study,ds,plans,enc=prepare(parent,out);out=Path(out)
 run='b1_random_s17';rid=identity(study,run);rid['purpose']='separate_smoke_not_main_fit'
 original=parent_state(parent,run);state=extend_state(original,rid)
 folder=out/'smoke';folder.mkdir(exist_ok=True)
 # Repeated smoke tests restart from the immutable epoch-1 parent, never from main continuations.
 for p in [folder/'training_state.pt',folder/'replay.jsonl']:
  if p.exists():p.unlink()
 base,tok=P.model_and_tokenizer();model=P.add_adapter(base,17);set_state(model,state);model.eval()
 replay=P.evaluate(model,tok,ds['probe'][:16],ds['system'],ds['labels'],folder,'replay',rid,True)
 saved=[json.loads(s) for s in (folder/'replay.jsonl').read_text().splitlines()]
 old=[json.loads(s) for s in (Path(parent)/'runs'/run/'probe_constrained.jsonl').read_text().splitlines()][:16]
 assert [p['prediction'] for p in saved]==[p['prediction'] for p in old],'Epoch-1 replay differs from audited parent; stop.'
 data=[enc[i] for i in plans['b1_random']['indices']]
 updated=train_until(model,tok,data,17,folder,rid,state,2,stop_after_updates=1)
 order=list(range(len(data)));random.Random(17+1000003).shuffle(order)
 assert updated['stats']['successful_updates']==78
 assert updated['stats']['seen_tokens']==original['stats']['seen_tokens']+sum(data[i]['total_tokens'] for i in order[:16])
 assert updated['stats']['target_tokens']==original['stats']['target_tokens']+sum(data[i]['target_tokens'] for i in order[:16])
 # Verify an actual restored checkpoint on a fresh base model.
 item=tok('A short bank query',return_tensors='pt').to('cuda');model.eval()
 with torch.inference_mode():expected=model(**item).logits[:,-1,:].float().cpu()
 del model,base;gc.collect();torch.cuda.empty_cache()
 base,_=P.model_and_tokenizer();model=P.add_adapter(base,17);set_state(model,updated);model.eval()
 with torch.inference_mode():actual=model(**item).logits[:,-1,:].float().cpu()
 assert torch.allclose(expected,actual,atol=.02,rtol=.002)
 P.atomic_json(out/'smoke_pass.json',dict(continuation_sha256=study['continuation_sha256'],gpu_identity=study['parent_gpu_identity'],
  checks=['six_parent_checkpoint_hashes','epoch1_adapter_matches_saved_adapter','16_parent_probe_predictions_replayed','restored_optimizer_one_successful_update','checkpoint_reload_logits'],
  global_updates=78,note='Separate smoke only; main fits still start from their original epoch-1 checkpoints.'))
 del model,base;gc.collect();torch.cuda.empty_cache();say('CONTINUATION SMOKE PASS')

def run(parent,out):
 import torch
 study,ds,plans,enc=prepare(parent,out);out=Path(out)
 smoke_record=read(out/'smoke_pass.json');assert smoke_record['continuation_sha256']==study['continuation_sha256']
 assert smoke_record['gpu_identity']==study['parent_gpu_identity']
 jobs=run_ids();random.Random(7708).shuffle(jobs)
 for index,name in enumerate(jobs,1):
  folder=out/'runs'/name;folder.mkdir(parents=True,exist_ok=True);rid=identity(study,name)
  final=folder/'complete.json'
  if final.exists():assert read(final)['identity']==rid;say('SKIP completed',name);continue
  method=name.split('_')[1];seed=int(name.rsplit('s',1)[1]);plan=plans['b1_'+method]
  say('CONTINUATION',index,'/6:',name)
  base,tok=P.model_and_tokenizer();model=P.add_adapter(base,seed)
  state=current_state(parent,out,name,rid);set_state(model,state)
  try:
   epoch1=folder/'epoch_1/result.json'
   if not epoch1.exists():
    assert state['stats']['next_update']==77,'Epoch-1 development result missing after later training; stop.'
    endpoint(model,tok,ds,folder,1,rid,state['stats'],parent_probe=read(Path(parent)/'runs'/name/'result.json')['probe'])
   else:assert read(epoch1)['identity']==dict(**rid,epoch=1)
   data=[enc[i] for i in plan['indices']]
   for target in [2,4]:
    result=folder/f'epoch_{target}/result.json'
    if result.exists():
     assert read(result)['identity']==dict(**rid,epoch=target);continue
    assert state['stats']['next_update']<=target*77,'Missing endpoint result after training advanced; stop.'
    state=train_until(model,tok,data,seed,folder,rid,state,target)
    endpoint(model,tok,ds,folder,target,rid,state['stats'],probe=target==4)
   P.atomic_json(final,dict(identity=rid,completed_epochs=[1,2,4],final_updates=308,added_updates=231,
    final_epoch_fixed=True,method=method,seed=seed))
   if (folder/'failure.json').exists():(folder/'failure.json').unlink()
  except Exception as exc:
   P.atomic_json(folder/'failure.json',dict(identity=rid,error=repr(exc)));raise
  finally:
   del model,base;gc.collect();torch.cuda.empty_cache()
  report(out,partial=True)
 report(out)

def rescore(path,rows,labels,eid):
 predictions=[json.loads(s) for s in Path(path).read_text().splitlines()]
 assert len(predictions)==len(rows)
 for row,pred in zip(rows,predictions):
  assert pred['identity']==eid and pred['row_id']==P.row_id(row) and pred['target']==row['category']
  valid,schema,label=P.parse_output(pred['output'],labels)
  assert valid and schema and label==pred['prediction'] and pred['exact']==(label==row['category'])
 return P.metrics(rows,[p['prediction'] for p in predictions])

def report(out,partial=False):
 out=Path(out);study=read(out/'study.json');assert study['continuation_sha256']==cfg_hash()
 ds=read(out/'parent_metadata/data.json');rows=[];completed=0
 for name in run_ids():
  folder=out/'runs'/name
  for epoch in [1,2,4]:
   path=folder/f'epoch_{epoch}/result.json'
   if not path.exists():continue
   r=read(path);assert r['identity']==dict(**identity(study,name),epoch=epoch)
   dev=rescore(path.parent/'development_constrained.jsonl',ds['development'],ds['labels'],r['identity'])
   assert abs(dev['macro_accuracy']-r['development']['macro_accuracy'])<1e-12
   if epoch==4:
    probe=rescore(path.parent/'probe_constrained.jsonl',ds['probe'],ds['labels'],r['identity'])
    assert abs(probe['macro_accuracy']-r['probe']['macro_accuracy'])<1e-12
   elif epoch==1:
    original=read(out/'parent_metadata'/'runs'/name/'result.json');assert r['probe']==original['probe'];probe=r['probe']
   else:assert r['probe'] is None;probe=None
   st=r['training'];assert st['successful_updates']==st['next_update']==epoch*77 and st['skipped_updates']==0
   rows.append(dict(run=name,method=name.split('_')[1],seed=int(name.rsplit('s',1)[1]),epoch=epoch,
    development_macro=dev['macro_accuracy'],probe_macro=probe['macro_accuracy'] if probe else None,
    total_updates=st['successful_updates'],cumulative_tokens=st['seen_tokens'],target_tokens=st['target_tokens'],
    padded_positions=st['padded_positions'],cumulative_training_seconds=st['training_seconds']))
  if (folder/'complete.json').exists():
   done=read(folder/'complete.json');assert done['identity']==identity(study,name)
   assert len([r for r in rows if r['run']==name])==3;completed+=1
 if rows:
  with (out/'summary.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 means=[]
 for method in CONFIG['methods']:
  for epoch in [1,2,4]:
   rr=[r for r in rows if r['method']==method and r['epoch']==epoch]
   if len(rr)==2:
    means.append(dict(method=method,epoch=epoch,development_macro=statistics.mean(r['development_macro'] for r in rr),
     probe_macro=statistics.mean(r['probe_macro'] for r in rr) if epoch in [1,4] else None))
 analysis=dict(status='complete' if completed==6 else 'partial',completed_continuations=completed,
  expected=6,method_epoch_means=means,
  note='Adaptive exploratory diagnostic on one fixed selection block and two optimizer seeds. Epoch 4 is the fixed endpoint; no epoch-2 probe evaluation or checkpoint cherry-picking. No confidence interval or significance claim.')
 P.atomic_json(out/'analysis.json',analysis);say(json.dumps(analysis,indent=2))
 if not partial:assert completed==6,'Incomplete study; resume training. Partial results are exportable.'
 return analysis

def export(out):
 out=Path(out);target=Path('/content')/CONFIG['output_archive'] if Path('/content').exists() else out.parent/CONFIG['output_archive']
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(out.rglob('*')):
   if p.is_file() and not p.name.endswith('.tmp'):z.write(p,Path(out.name)/p.relative_to(out))
 with zipfile.ZipFile(target) as z:assert z.testzip() is None
 say('ARCHIVE READY',target,'bytes',target.stat().st_size)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('command',choices=['prepare','smoke','run','report','export']);ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
 if args.command=='prepare':prepare(args.parent,args.out)
 elif args.command=='smoke':smoke(args.parent,args.out)
 elif args.command=='run':run(args.parent,args.out)
 elif args.command=='report':report(args.out)
 elif args.command=='export':export(args.out)
if __name__=='__main__':main()
