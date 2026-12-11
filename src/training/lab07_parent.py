"""BANKING77 exploratory selector-transfer lab. CLI entry point embedded in lab07.
Data: PolyAI BANKING77 (Casanueva et al., 2020), CC BY 4.0.
No official test data. No novel-method or confirmatory-result claim.
"""
import argparse, base64, collections, contextlib, csv, gc, gzip, hashlib, io
import json, math, os, platform, random, shutil, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np

METHODS = ('random', 'lexical', 'semantic')
CFG = dict(study='banking77_transfer_v1', model='Qwen/Qwen2.5-0.5B-Instruct',
 revision='7ae557604adf67be50417f59c2c2f167def9a775',
 encoder='sentence-transformers/all-MiniLM-L6-v2',
 encoder_revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41',
 block_seeds=[1101, 2202, 3303], optimizer_seeds=[17,42],
 probe_seed=411, historical_selection_seed=101, core_per_intent=4,
 selected_per_intent=16, length_strata=4, additions_per_stratum=3,
 max_token_mismatch=0.01, epochs=1, learning_rate=2e-4,
 micro_batch=2, accumulation=8, eval_batch=16, max_new_tokens=32,
 lora_rank=8, lora_alpha=16, lora_dropout=0.0,
 target_modules=['q_proj','v_proj'], weight_decay=0.01,
 adam_betas=[0.9,0.999], adam_epsilon=1e-8, clip_norm=1.0,
 checkpoint_every_updates=10, encoder_max_tokens=256,
 encoder_batch=64, primary_decoder='greedy_canonical_json_trie',
 primary_split='historical_exploratory_probe_2246',
 unrestricted_split='one_fixed_development_query_per_intent_77',
 checkpoint_rule='fixed_final_one_pass_no_validation_selection',
 tie_rule='method_order_random_lexical_semantic',
 status='exploratory diagnostic; not a novel method or preregistration')
SOURCE_SHA='b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b'

def normalize(t): return ' '.join(t.casefold().split())
def digest(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def row_id(row): return hashlib.sha256(normalize(row['text']).encode()).hexdigest()
def atomic_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));os.replace(tmp,path)
def read_json(p): return json.loads(Path(p).read_text())
def say(*x): print(*x,flush=True)
def source_hash(): return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def imports():
 import torch, transformers
 # This text-only lab never imports optional image/audio backends inherited from Colab.
 import transformers.utils.import_utils as iu
 iu._torchvision_available=False; iu._librosa_available=False
 from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
 import peft
 return torch,transformers,peft,AutoTokenizer,AutoModel,AutoModelForCausalLM

def versions():
 import importlib.metadata as md
 d={x:md.version(x) for x in ['torch','transformers','peft','accelerate','huggingface-hub','numpy','scipy','scikit-learn','tokenizers']}
 d['python']=platform.python_version()
 return d

def make_splits(payload):
 pool=payload['training_pool'];dev=payload['validation']
 assert (len(pool),len(dev))==(9614,385)
 assert len({row_id(r) for r in pool+dev})==9999
 by=collections.defaultdict(list)
 for r in pool: by[r['category']].append(r)
 rng=random.Random(101);probe_rng=random.Random(411)
 reference=[];probe=[]
 for label in sorted(by):
  candidates=list(by[label]);rng.shuffle(candidates)
  old=[row_id(r) for r in payload['larger_subset'] if r['category']==label]
  assert [row_id(r) for r in candidates[:16]]==old
  held=probe_rng.sample(candidates[16:],min(30,(len(candidates)-16)//2))
  held_ids={row_id(r) for r in held}
  reference.extend(r for r in candidates if row_id(r) not in held_ids)
  probe.extend(held)
 assert (len(reference),len(probe))==(7368,2246)
 assert not {row_id(r) for r in reference}&{row_id(r) for r in probe+dev}
 assert not {row_id(r) for r in probe}&{row_id(r) for r in dev}
 labels=sorted(by); assert len(labels)==77
 return reference,dev,probe,labels

def system_prompt(labels):
 return ('Classify the banking query into exactly one allowed intent. '
 'Return only JSON with one key, "intent", whose value is the '
 'exact intent name. Do not include explanations or markdown.\nAllowed intents:\n'+'\n'.join(labels))
def messages(row,system):
 return [{'role':'system','content':system},{'role':'user','content':row['text']}]
def prompt_ids(tok,row,system):
 p=tok.apply_chat_template(messages(row,system),tokenize=True,add_generation_prompt=True,return_dict=True)
 return list(p['input_ids'])
def encode_row(tok,row,system):
 p=prompt_ids(tok,row,system)
 a=tok.encode(json.dumps({'intent':row['category']},separators=(',',':')),add_special_tokens=False)+[tok.eos_token_id]
 return dict(input_ids=p+a,labels=[-100]*len(p)+a,total_tokens=len(p)+len(a),target_tokens=len(a))

def select_indices(sim,core,bins,seed,method):
 """Facility-location marginal gain with shared cardinality/stratum constraints."""
 assert len(core)==4 and len(bins)==4 and all(len(b)>=3 for b in bins)
 chosen=list(core);remaining=[3]*4
 index_bin={i:b for b,inds in enumerate(bins) for i in inds}
 if method=='random':
  rng=random.Random(seed)
  for b in bins: chosen.extend(rng.sample(list(b),3))
  return chosen
 cover=sim[:,chosen].max(axis=1)
 for _ in range(12):
  gains=np.maximum(sim-cover[:,None],0).sum(axis=0)
  allowed=[i for i,b in index_bin.items() if remaining[b]>0 and i not in chosen]
  assert allowed
  # Stable row order resolves equal objective gains.
  new=max(allowed,key=lambda i:(float(gains[i]),-i))
  chosen.append(new);remaining[index_bin[new]]-=1
  cover=np.maximum(cover,sim[:,new])
 assert remaining==[0]*4
 return chosen

def make_manifests(reference,encoded,lex_features,sem_features,labels):
 by=collections.defaultdict(list)
 for i,r in enumerate(reference):by[r['category']].append(i)
 plans=[]
 for block,seed in enumerate(CFG['block_seeds']):
  rng=random.Random(seed); selected={m:[] for m in METHODS};cores=[];strata_record={}
  for label in labels:
   glob=by[label];n=len(glob)
   core=rng.sample(list(range(n)),4);cores.extend(glob[i] for i in core)
   rest=sorted((i for i in range(n) if i not in core),key=lambda i:(encoded[glob[i]]['total_tokens'],row_id(reference[glob[i]])))
   bins=[list(map(int,b)) for b in np.array_split(rest,4)]
   mats={}
   for name,features in [('lexical',lex_features),('semantic',sem_features)]:
    v=features[glob];sim=v@v.T
    if hasattr(sim,'toarray'):sim=sim.toarray()
    sim=np.maximum(np.asarray(sim,dtype=np.float32),0)
    np.fill_diagonal(sim,0);mats[name]=sim
   for method in METHODS:
    chosen=select_indices(mats.get(method),core,bins,seed+1009*labels.index(label),'random' if method=='random' else 'coverage')
    selected[method].extend(glob[i] for i in chosen)
   strata_record[label]={'core':[row_id(reference[glob[i]]) for i in core],
    'strata':[[row_id(reference[glob[i]]) for i in b] for b in bins],
    'additions_per_stratum':3}
  block_plans=[]
  for method,indices in selected.items():
   # Training row order follows reference order. Optimizer seeds shuffle it later.
   indices=sorted(indices)
   rows=[reference[i] for i in indices]
   assert len(rows)==1232 and len(set(indices))==1232
   assert set(cores)<=set(indices)
   assert set(collections.Counter(r['category'] for r in rows).values())=={16}
   p=dict(id=f'b{block+1}_{method}',block=block+1,block_seed=seed,method=method,
    indices=indices,row_ids=[row_id(r) for r in rows],core_ids=[row_id(reference[i]) for i in cores],
    total_tokens=sum(encoded[i]['total_tokens'] for i in indices),
    target_tokens=sum(encoded[i]['target_tokens'] for i in indices),
    max_sequence_length=max(encoded[i]['total_tokens'] for i in indices),strata=strata_record)
   p['subset_sha256']=digest(p['row_ids']);block_plans.append(p)
  totals=[p['total_tokens'] for p in block_plans]
  mismatch=(max(totals)-min(totals))/min(totals)
  assert len({p['target_tokens'] for p in block_plans})==1
  for p in block_plans:p['within_block_token_mismatch']=mismatch
  if mismatch>CFG['max_token_mismatch']:
   raise RuntimeError(f'Block {block+1}: token mismatch {mismatch:.3%} exceeds 1%; STOP. No GPU training. Report this diagnostic; do not silently rebalance after outcomes.')
  plans.extend(block_plans)
 return plans

def embed(tok,model,texts,batch=64):
 import torch
 outputs=[];truncated=0
 model.eval()
 with torch.inference_mode():
  for start in range(0,len(texts),batch):
   subset=texts[start:start+batch]
   # Audit truncation before fixed-cap encoding.
   lengths=[len(x) for x in tok(subset,add_special_tokens=True,truncation=False)['input_ids']]
   truncated+=sum(x>CFG['encoder_max_tokens'] for x in lengths)
   a=tok(subset,padding=True,truncation=True,max_length=CFG['encoder_max_tokens'],return_tensors='pt')
   hidden=model(**a).last_hidden_state
   mask=a['attention_mask'].unsqueeze(-1).to(hidden.dtype)
   v=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
   v=torch.nn.functional.normalize(v,p=2,dim=1)
   outputs.append(v.cpu().numpy())
 return np.concatenate(outputs),truncated

def macro_accuracy(target,pred):
 by=collections.defaultdict(list)
 for y,p in zip(target,pred):by[y].append(y==p)
 return float(np.mean([np.mean(v) for v in by.values()]))
def metrics(rows,pred):
 assert len(rows)==len(pred)
 y=[r['category'] for r in rows]
 return {'micro_accuracy':float(np.mean([a==b for a,b in zip(y,pred)])),
 'macro_accuracy':macro_accuracy(y,pred),'examples':len(rows)}

def prepare(root,payload_path,local_tokenizer=None,local_encoder=None):
 torch,tf,peft,AT,AM,AC=imports()
 root=Path(root);root.mkdir(parents=True,exist_ok=True)
 payload=read_json(payload_path);source=digest(payload)
 if (root/'prepared.json').exists():
  prior=read_json(root/'prepared.json')
  assert prior['code_sha256']==source_hash() and prior['data_sha256']==source and prior['config']==CFG,'Existing study differs: preserve it and use a new output folder.'
  assert prior['versions']==versions(),'Dependencies changed; use a matching runtime or a new study folder.'
  verify(root);say('Preparation already complete; verified saved manifests.');return
 reference,dev,probe,labels=make_splits(payload);system=system_prompt(labels)
 tok=AT.from_pretrained(local_tokenizer or CFG['model'],**({} if local_tokenizer else {'revision':CFG['revision']}))
 encoded=[encode_row(tok,r,system) for r in reference]
 assert max(x['total_tokens'] for x in encoded)<1024,'Unexpected sequence length; no silent truncation.'
 from sklearn.feature_extraction.text import TfidfVectorizer
 vec=TfidfVectorizer(analyzer='char',ngram_range=(3,5),sublinear_tf=True)
 lex=vec.fit_transform([normalize(r['text']) for r in reference])
 t=time.perf_counter()
 et=AT.from_pretrained(local_encoder or CFG['encoder'],**({} if local_encoder else {'revision':CFG['encoder_revision']}))
 em=AM.from_pretrained(local_encoder or CFG['encoder'],**({} if local_encoder else {'revision':CFG['encoder_revision']}))
 torch.set_num_threads(min(4,os.cpu_count() or 1))
 sem,trunc_ref=embed(et,em,[r['text'] for r in reference])
 encoder_ref_seconds=time.perf_counter()-t
 t=time.perf_counter();plans=make_manifests(reference,encoded,lex,sem,labels)
 selection_seconds=time.perf_counter()-t
 # Evaluation embedding occurs only after the subset manifests have been chosen.
 sem_eval,trunc_eval=embed(et,em,[r['text'] for r in dev+probe])
 del em;gc.collect()
 ds=dict(reference=reference,development=dev,probe=probe,labels=labels,system=system)
 atomic_json(root/'data.json',ds);atomic_json(root/'manifests.json',plans)
 with gzip.open(root/'encoded_reference.json.gz','wt') as f:json.dump(encoded,f,separators=(',',':'))
 cpu_records=[]
 from sklearn.pipeline import Pipeline,FeatureUnion
 from sklearn.svm import LinearSVC
 for p in plans:
  indices=p['indices'];rows=[reference[i] for i in indices]
  target=[r['category'] for r in rows]
  clf=Pipeline([('features',FeatureUnion([
   ('word',TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)),
   ('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True))])),
   ('classifier',LinearSVC(C=1.,random_state=42,dual='auto',max_iter=10000))])
  t=time.perf_counter();clf.fit([r['text'] for r in rows],target)
  pred=clf.predict([r['text'] for r in dev+probe]).tolist()
  fit_seconds=time.perf_counter()-t
  proto=np.stack([sem[[i for i in indices if reference[i]['category']==label]].mean(0) for label in labels])
  proto/=np.maximum(np.linalg.norm(proto,axis=1,keepdims=True),1e-12)
  semantic_pred=[labels[i] for i in np.argmax(sem_eval@proto.T,axis=1)]
  for consumer,preds in [('tfidf',pred),('minilm_prototype',semantic_pred)]:
   rec=dict(subset=p['id'],consumer=consumer,development=metrics(dev,preds[:len(dev)]),
    probe=metrics(probe,preds[len(dev):]),predictions=preds,
    tfidf_fit_predict_seconds=fit_seconds if consumer=='tfidf' else None)
   cpu_records.append(rec)
  say('CPU',p['id'],{c['consumer']:round(c['probe']['macro_accuracy'],4) for c in cpu_records[-2:]},'tokens',p['total_tokens'])
 atomic_json(root/'cpu_results.json',cpu_records)
 # Fixed secondary development panel: first saved query for each intent.
 panel=[next(r for r in dev if r['category']==label) for label in labels]
 atomic_json(root/'unrestricted_panel.json',panel)
 prepared=dict(config=CFG,versions=versions(),code_sha256=source_hash(),data_sha256=source,
  original_csv_sha256=SOURCE_SHA,manifests_sha256=digest(plans),data_split_sha256=digest(ds),
  encoded_sha256=digest(encoded),tokenizer_sha256=hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest(),
  encoder_reference_seconds=encoder_ref_seconds,selection_seconds=selection_seconds,
  encoder_truncated_reference=trunc_ref,encoder_truncated_evaluation=trunc_eval,
  counts={k:len(ds[k]) for k in ['reference','development','probe']},
  primary='lexical minus random, mean optimizer seeds within block then mean blocks',
  note='All probe results exploratory; no official test, no formal preregistration.')
 prepared['study_sha256']=digest(prepared)
 atomic_json(root/'prepared.json',prepared)
 verify(root);say('PREPARATION PASS. Nine subsets; all token mismatches <=1%.')

def load_encoded(root):
 with gzip.open(Path(root)/'encoded_reference.json.gz','rt') as f:return json.load(f)

def verify(root):
 root=Path(root);prep=read_json(root/'prepared.json');ds=read_json(root/'data.json')
 plans=read_json(root/'manifests.json');enc=load_encoded(root)
 assert len(plans)==9 and len({p['id'] for p in plans})==9
 assert prep['config']==CFG and prep['code_sha256']==source_hash()
 assert prep['versions']==versions(),'Dependency change: do not mix runs across environments.'
 assert prep['manifests_sha256']==digest(plans) and prep['data_split_sha256']==digest(ds)
 assert prep['encoded_sha256']==digest(enc)
 h=dict(prep);h.pop('study_sha256');assert digest(h)==prep['study_sha256']
 refs=ds['reference'];forbidden={row_id(r) for r in ds['development']+ds['probe']}
 for p in plans:
  rows=[refs[i] for i in p['indices']];ids=[row_id(r) for r in rows]
  assert len(ids)==1232 and len(set(ids))==1232
  assert ids==p['row_ids'] and digest(ids)==p['subset_sha256']
  assert not set(ids)&forbidden and set(p['core_ids'])<=set(ids)
  assert set(collections.Counter(r['category'] for r in rows).values())=={16}
  selected=set(ids)
  for label,s in p['strata'].items():
   assert set(s['core'])<=selected
   assert all(len(set(b)&selected)==3 for b in s['strata'])
  assert p['total_tokens']==sum(enc[i]['total_tokens'] for i in p['indices'])
  assert p['target_tokens']==sum(enc[i]['target_tokens'] for i in p['indices'])
 for block in [1,2,3]:
  pp=[p for p in plans if p['block']==block];assert len(pp)==3
  assert len({tuple(p['core_ids']) for p in pp})==1
  totals=[p['total_tokens'] for p in pp]
  assert (max(totals)-min(totals))/min(totals)<=0.01
  assert len({p['target_tokens'] for p in pp})==1
 say('AUDIT PASS: hashes, nine subsets, core/stratum counts, split disjointness, targets and length budget.')
 return prep,ds,plans,enc

def trie_for(tok,labels):
 trie={};sequences=[]
 for label in labels:
  seq=tok.encode(json.dumps({'intent':label},separators=(',',':')),add_special_tokens=False)+[tok.eos_token_id]
  assert len(seq)<=CFG['max_new_tokens']
  sequences.append(seq);node=trie
  for token in seq:node=node.setdefault(token,{})
 return trie,sequences

def trie_allowed(trie,prefix,eos):
 # HF may query already-finished batch rows again, with padding after EOS.
 if eos in prefix:return [eos]
 node=trie
 for token in prefix:
  if token not in node:raise ValueError('Generated prefix is outside canonical label trie.')
  node=node[token]
 return sorted(node) if node else [eos]

def parse_output(text,labels):
 try:p=json.loads(text.strip());valid=True
 except (ValueError,TypeError):p=None;valid=False
 schema=isinstance(p,dict) and set(p)=={'intent'} and isinstance(p.get('intent'),str) and p['intent'] in labels
 return valid,bool(schema),p['intent'] if schema else None

def collate(items,pad,device):
 import torch
 n=math.ceil(max(len(x['input_ids']) for x in items)/8)*8
 out={k:[] for k in ['input_ids','attention_mask','labels']}
 for x in items:
  size=len(x['input_ids']);padding=n-size
  out['input_ids'].append(x['input_ids']+[pad]*padding)
  out['attention_mask'].append([1]*size+[0]*padding)
  out['labels'].append(x['labels']+[-100]*padding)
 return {k:torch.tensor(v,dtype=torch.long,device=device) for k,v in out.items()}

def model_and_tokenizer(device='cuda',tiny=False):
 torch,tf,peft,AT,AM,AC=imports()
 if tiny:raise ValueError('Use the separate local CPU verification harness for tiny fixtures.')
 tok=AT.from_pretrained(CFG['model'],revision=CFG['revision']);tok.padding_side='left'
 if tok.pad_token_id is None:tok.pad_token=tok.eos_token
 base=AC.from_pretrained(CFG['model'],revision=CFG['revision'],dtype=torch.float16,attn_implementation='sdpa').to(device)
 # Explicit GenerationConfig avoids inherited temperature/top-p/top-k warnings.
 from transformers import GenerationConfig
 base.generation_config=GenerationConfig(do_sample=False,num_beams=1,use_cache=True,
  pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,max_new_tokens=CFG['max_new_tokens'])
 return base,tok

def add_adapter(base,seed):
 import torch
 from transformers import set_seed
 from peft import LoraConfig,get_peft_model
 set_seed(seed)
 model=get_peft_model(base,LoraConfig(task_type='CAUSAL_LM',r=8,lora_alpha=16,
  lora_dropout=0.,target_modules=['q_proj','v_proj'],bias='none'))
 for n,p in model.named_parameters():
  if p.requires_grad:
   assert 'lora_' in n;p.data=p.data.float()
 assert sum(p.numel() for p in model.parameters() if p.requires_grad)==540672
 return model

def rng_state():
 import torch
 return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
def restore_rng(s):
 import torch
 random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch']);torch.cuda.set_rng_state_all(s['cuda'])
def torch_atomic(path,obj):
 import torch
 tmp=Path(str(path)+'.tmp');torch.save(obj,tmp);os.replace(tmp,path)

def train(model,tok,data,seed,folder,identity,limit_updates=None):
 import torch
 from peft import get_peft_model_state_dict,set_peft_model_state_dict
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
 params=[p for p in model.parameters() if p.requires_grad]
 device=next(model.parameters()).device;is_cuda=device.type=='cuda'
 opt=torch.optim.AdamW(params,lr=CFG['learning_rate'],weight_decay=CFG['weight_decay'],
  betas=tuple(CFG['adam_betas']),eps=CFG['adam_epsilon'])
 scaler=torch.amp.GradScaler('cuda',enabled=is_cuda);order=list(range(len(data)));random.Random(seed).shuffle(order)
 effective=CFG['micro_batch']*CFG['accumulation'];nupdates=math.ceil(len(order)/effective)
 if limit_updates is not None:nupdates=min(nupdates,limit_updates)
 state_path=folder/'training_state.pt'
 stats=dict(next_update=0,successful_updates=0,skipped_updates=0,seen_tokens=0,target_tokens=0,
  padded_positions=0,weighted_loss=0.,training_seconds=0.,peak_gpu_gib=0.,history=[])
 if state_path.exists():
  saved=torch.load(state_path,map_location='cpu',weights_only=False) # only this notebook's trusted checkpoint
  assert saved['identity']==identity,'Checkpoint identity differs; stop rather than mix experiments.'
  set_peft_model_state_dict(model,saved['adapter']);opt.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved['scaler'])
  for v in opt.state.values():
   for k,x in v.items():
    if torch.is_tensor(x) and k!='step':v[k]=x.to(device)
  stats=saved['stats'];restore_rng(saved['rng'])
  say('RESUME',folder.name,'at update',stats['next_update'],'of',nupdates)
 model.config.use_cache=False;model.train()
 if is_cuda:torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
 last_saved=time.perf_counter()
 def checkpoint():
  nonlocal last_saved
  if is_cuda:torch.cuda.synchronize()
  now=time.perf_counter();stats['training_seconds']+=now-last_saved
  stats['peak_gpu_gib']=max(stats['peak_gpu_gib'],torch.cuda.max_memory_allocated()/1024**3 if is_cuda else 0.)
  saved=dict(identity=identity,adapter={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()},
   optimizer=opt.state_dict(),scaler=scaler.state_dict(),stats=stats,rng=rng_state())
  torch_atomic(state_path,saved);last_saved=time.perf_counter()
 for update in range(stats['next_update'],nupdates):
  group=[data[i] for i in order[update*effective:(update+1)*effective]]
  group_targets=sum(x['target_tokens'] for x in group);opt.zero_grad(set_to_none=True)
  for start in range(0,len(group),CFG['micro_batch']):
   micro=group[start:start+CFG['micro_batch']];b=collate(micro,tok.pad_token_id,device)
   targets=int((b['labels'][:,1:]!=-100).sum());assert targets==sum(x['target_tokens'] for x in micro)
   with (torch.autocast(device_type='cuda',dtype=torch.float16) if is_cuda else contextlib.nullcontext()):loss=model(**b,use_cache=False).loss
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss: stop; no silently accepted result.')
   scaler.scale(loss*(targets/group_targets)).backward()
   stats['weighted_loss']+=float(loss.detach())*targets
   stats['seen_tokens']+=sum(x['total_tokens'] for x in micro);stats['target_tokens']+=targets
   stats['padded_positions']+=b['input_ids'].numel()
  scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_(params,CFG['clip_norm'])
  if not torch.isfinite(norm):raise RuntimeError('Nonfinite gradient norm: stop and inspect.')
  old=scaler.get_scale();scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
  skipped=scaler.get_scale()<old
  stats['skipped_updates']+=int(skipped);stats['successful_updates']+=int(not skipped)
  if skipped:raise RuntimeError('Optimizer step skipped: invalid matched-update run; stop and inspect.')
  stats['next_update']=update+1
  if (update+1)%CFG['checkpoint_every_updates']==0 or update+1==nupdates:
   stats['history'].append(dict(update=update+1,assistant_loss=stats['weighted_loss']/stats['target_tokens']))
   checkpoint();say(folder.name,stats['history'][-1])
 assert stats['successful_updates']==nupdates and stats['skipped_updates']==0
 if limit_updates is None:
  assert stats['seen_tokens']==sum(x['total_tokens'] for x in data)
  assert stats['target_tokens']==sum(x['target_tokens'] for x in data)
 model.save_pretrained(folder/'adapter',safe_serialization=True)
 atomic_json(folder/'training_metrics.json',stats)
 return stats

def evaluate(model,tok,rows,system,labels,folder,name,identity,constrained=True):
 import torch
 path=Path(folder)/(name+'.jsonl');done=[]
 if path.exists():
  lines=path.read_text().splitlines()
  # Recover only complete JSON lines. A truncated final write is discarded.
  for idx,line in enumerate(lines):
   try:done.append(json.loads(line))
   except json.JSONDecodeError:
    assert idx==len(lines)-1,'Corrupt prediction file in middle; stop.'
  if len(done)<len(lines):
   path.write_text(''.join(json.dumps(r)+'\n' for r in done))
 for i,p in enumerate(done):
  assert i<len(rows) and p['row_id']==row_id(rows[i]) and p['identity']==identity
 assert len(done)<=len(rows)
 trie,_=trie_for(tok,labels);model.eval();model.config.use_cache=True
 start_time=time.perf_counter()
 with torch.inference_mode():
  for start in range(len(done),len(rows),CFG['eval_batch']):
   group=rows[start:start+CFG['eval_batch']]
   texts=[tok.apply_chat_template(messages(r,system),tokenize=False,add_generation_prompt=True) for r in group]
   inputs=tok(texts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda');prefix_len=inputs['input_ids'].shape[1]
   extra={}
   if constrained:
    extra['prefix_allowed_tokens_fn']=lambda batch_id,ids:trie_allowed(trie,ids[prefix_len:].tolist(),tok.eos_token_id)
   output=model.generate(**inputs,**extra,max_new_tokens=CFG['max_new_tokens'],do_sample=False,use_cache=True)
   answers=tok.batch_decode(output[:,prefix_len:],skip_special_tokens=True)
   with path.open('a') as f:
    for row,text in zip(group,answers):
     valid,schema,label=parse_output(text,labels)
     if constrained:assert schema,'Constrained decoder produced invalid JSON; stop.'
     rec=dict(identity=identity,row_id=row_id(row),target=row['category'],output=text,
      prediction=label,valid_json=valid,schema_ok=schema,exact=bool(label==row['category']))
     f.write(json.dumps(rec)+'\n');done.append(rec)
    f.flush();os.fsync(f.fileno())
   if (start//CFG['eval_batch'])%10==0:say(name,len(done),'/',len(rows))
 pred=[p['prediction'] for p in done];score=metrics(rows,pred)
 score.update(valid_json=float(np.mean([p['valid_json'] for p in done])),schema_ok=float(np.mean([p['schema_ok'] for p in done])),
  evaluation_session_seconds=time.perf_counter()-start_time)
 return score

def gpu_identity(prep):
 import torch
 assert torch.cuda.is_available(),'GPU missing: Runtime > Change runtime type > T4 GPU.'
 env=dict(versions=versions(),gpu=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
  capability=list(torch.cuda.get_device_capability(0)))
 return dict(study_sha256=prep['study_sha256'],environment=env)

def smoke(root):
 import torch
 prep,ds,plans,encoded=verify(root);identity=gpu_identity(prep);root=Path(root)
 from transformers import set_seed
 set_seed(991)
 folder=root/'smoke';folder.mkdir(exist_ok=True)
 atomic_json(folder/'identity.json',identity)
 base,tok=model_and_tokenizer();a=[ds['development'][i] for i in range(4)]
 # Deterministic no-op equality: fresh LoRA has zero B matrices.
 model=add_adapter(base,991);model.eval()
 item=tok(ds['system']+'\n'+a[0]['text'],return_tensors='pt').to('cuda')
 with torch.inference_mode():
  with model.disable_adapter():before=model(**item).logits[:,-1,:].float().cpu()
  after=model(**item).logits[:,-1,:].float().cpu()
 assert torch.equal(before,after),'Fresh adapter changed base logits.'
 p=plans[0];data=[encoded[i] for i in p['indices'][:32]]
 # Start smoke training afresh each invocation; full study checkpoints remain untouched.
 for f in [folder/'training_state.pt',folder/'constrained.jsonl']:
  if f.exists():f.unlink()
 stats=train(model,tok,data,991,folder,identity,limit_updates=2)
 score=evaluate(model,tok,a,ds['system'],ds['labels'],folder,'constrained',identity,True)
 # Save/reload adapter and compare last-position logits.
 with torch.inference_mode():expected=model(**item).logits[:,-1,:].float().cpu()
 del model,base;gc.collect();torch.cuda.empty_cache()
 from peft import PeftModel
 base,_=model_and_tokenizer();reloaded=PeftModel.from_pretrained(base,folder/'adapter').eval()
 with torch.inference_mode():actual=reloaded(**item).logits[:,-1,:].float().cpu()
 assert torch.allclose(expected,actual,atol=0.02,rtol=0.002),'Adapter reload changed logits beyond FP16 tolerance.'
 report=dict(identity=identity,pass_checks=['fresh_adapter_noop','2_successful_optimizer_updates','canonical_generation','adapter_reload_logits'],
  training=stats,evaluation=score,estimated_training_minutes_18=stats['training_seconds']/2*77*18/60,
  note='Estimate excludes full evaluation, repeated model loads, preparation and checkpoint I/O; not a quota promise.')
 atomic_json(root/'smoke_pass.json',report);say('SMOKE PASS',json.dumps(report,indent=2))
 del reloaded,base;gc.collect();torch.cuda.empty_cache()

def run(root):
 import torch
 prep,ds,plans,encoded=verify(root);root=Path(root);identity=gpu_identity(prep)
 smoke_pass=read_json(root/'smoke_pass.json');assert smoke_pass['identity']==identity,'Run smoke test in this GPU environment first.'
 envpath=root/'gpu_environment.json'
 if envpath.exists():assert read_json(envpath)==identity,'GPU/software changed; do not mix environments in one study.'
 else:atomic_json(envpath,identity)
 jobs=[(p,seed) for p in plans for seed in CFG['optimizer_seeds']]
 random.Random(7707).shuffle(jobs) # avoid method/time-order confounding; frozen before scores
 from transformers import set_seed
 for count,(p,seed) in enumerate(jobs,1):
  runid=p['id']+f'_s{seed}';folder=root/'runs'/runid;folder.mkdir(parents=True,exist_ok=True)
  rid=dict(**identity,run=runid,subset_sha256=p['subset_sha256'],optimizer_seed=seed)
  result_path=folder/'result.json'
  if result_path.exists():
   assert read_json(result_path)['identity']==rid;say('SKIP completed',runid);continue
  say('\nRUN',count,'/18',runid);set_seed(seed)
  base,tok=model_and_tokenizer();model=add_adapter(base,seed)
  data=[encoded[i] for i in p['indices']]
  try:
   stats=train(model,tok,data,seed,folder,rid)
   # Free training-only objects before inference (train scope already returned).
   gc.collect();torch.cuda.empty_cache()
   primary=evaluate(model,tok,ds['probe'],ds['system'],ds['labels'],folder,'probe_constrained',rid,True)
   panel=read_json(root/'unrestricted_panel.json')
   secondary=evaluate(model,tok,panel,ds['system'],ds['labels'],folder,'development_unrestricted77',rid,False)
   atomic_json(result_path,dict(identity=rid,block=p['block'],method=p['method'],seed=seed,
    training=stats,probe=primary,unrestricted_panel=secondary,subset_tokens=p['total_tokens'],
    token_mismatch=p['within_block_token_mismatch']))
   if (folder/'failure.json').exists():(folder/'failure.json').unlink()
  except Exception as exc:
   atomic_json(folder/'failure.json',dict(identity=rid,error=repr(exc),time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
   raise
  finally:
   del model,base;gc.collect();torch.cuda.empty_cache()
  say('COMPLETED',runid,primary)
  report(root,partial=True)
 report(root)

def report(root,partial=False):
 root=Path(root);prep,ds,plans,encoded=verify(root)
 records=[]
 for p in sorted((root/'runs').glob('*/result.json')) if (root/'runs').exists() else []:
  r=read_json(p);predpath=p.parent/'probe_constrained.jsonl'
  preds=[json.loads(line) for line in predpath.read_text().splitlines()]
  assert len(preds)==len(ds['probe'])
  for row,pred in zip(ds['probe'],preds):
   assert row_id(row)==pred['row_id'] and row['category']==pred['target'] and pred['identity']==r['identity']
   valid,schema,label=parse_output(pred['output'],ds['labels'])
   assert schema and pred['prediction']==label and pred['exact']==(label==row['category'])
  actual=metrics(ds['probe'],[p['prediction'] for p in preds])
  assert abs(actual['macro_accuracy']-r['probe']['macro_accuracy'])<1e-12
  records.append(r)
 rows=[dict(block=r['block'],method=r['method'],seed=r['seed'],probe_macro=r['probe']['macro_accuracy'],
  probe_micro=r['probe']['micro_accuracy'],unrestricted_schema=r['unrestricted_panel']['schema_ok'],
  training_seconds=r['training']['training_seconds'],peak_gpu_gib=r['training']['peak_gpu_gib'],
  tokens=r['training']['seen_tokens'],padded_positions=r['training']['padded_positions'],
  updates=r['training']['successful_updates'],skipped=r['training']['skipped_updates']) for r in records]
 if rows:
  with (root/'summary.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 block_summary=[];regrets=[];cpu=read_json(root/'cpu_results.json')
 for b in [1,2,3]:
  subset=[r for r in records if r['block']==b]
  if len(subset)!=6:continue
  mean={m:float(np.mean([r['probe']['macro_accuracy'] for r in subset if r['method']==m])) for m in METHODS}
  block_summary.append(dict(block=b,means=mean,lexical_minus_random=mean['lexical']-mean['random'],semantic_minus_random=mean['semantic']-mean['random']))
  for consumer in ['tfidf','minilm_prototype']:
   scored={m:next(r['probe']['macro_accuracy'] for r in cpu if r['consumer']==consumer and r['subset']==f'b{b}_{m}') for m in METHODS}
   winner=max(METHODS,key=lambda m:scored[m])
   regrets.append(dict(block=b,consumer=consumer,cpu_recommendation=winner,observed_lora_regret=max(mean.values())-mean[winner]))
 result=dict(status='complete' if len(records)==18 else 'partial',completed=len(records),expected=18,
  primary_contrast='lexical minus random; average optimizer seeds within selection block, then average blocks',
  block_results=block_summary,recommendation_regret=regrets,
  mean_lexical_minus_random=float(np.mean([b['lexical_minus_random'] for b in block_summary])) if block_summary else None,
  note='Exploratory; three independent selection blocks, not 18 independent selection replicates. No population CI, significance or equivalence claim.')
 atomic_json(root/'analysis.json',result)
 say('RESULTS',json.dumps(result,indent=2))
 if not partial:assert len(records)==18,'Grid incomplete. Rerun the training cell to resume; partial archive remains exportable.'
 return result

def export(root):
 root=Path(root);target=Path('/content/banking77_transfer_results.zip') if Path('/content').exists() else root.parent/'banking77_transfer_results.zip'
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(root.rglob('*')):
   if p.is_file() and not p.name.endswith('.tmp'):
    z.write(p,Path(root.name)/p.relative_to(root))
 with zipfile.ZipFile(target) as z:assert z.testzip() is None
 say('ARCHIVE READY:',target,'bytes:',target.stat().st_size)
 return target

def main():
 parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','verify','smoke','run','report','export'])
 parser.add_argument('--root',required=True,type=Path);parser.add_argument('--payload',type=Path)
 parser.add_argument('--local-tokenizer');parser.add_argument('--local-encoder');args=parser.parse_args()
 if args.command=='prepare':prepare(args.root,args.payload,args.local_tokenizer,args.local_encoder)
 elif args.command=='verify':verify(args.root)
 elif args.command=='smoke':smoke(args.root)
 elif args.command=='run':run(args.root)
 elif args.command=='report':report(args.root)
 elif args.command=='export':export(args.root)
if __name__=='__main__':main()
