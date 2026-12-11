"""Recover frozen MiniLM cosine scores and run fixed CPU routing comparisons.
No LoRA inference or training. All evaluation remains retrospective exploratory.
"""
import argparse,collections,csv,hashlib,json,math,os,platform,time,zipfile
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LogisticRegression

REVISION='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def row_id(r): return hashlib.sha256(' '.join(r['text'].casefold().split()).encode()).hexdigest()
def dump(p,v): Path(p).write_text(json.dumps(v,indent=2,allow_nan=False))
def macro(c,g):
    groups=collections.defaultdict(list)
    for a,b in zip(c,g):groups[b].append(float(a))
    return float(np.mean([np.mean(v) for v in groups.values()]))
def write_csv(p,rows):
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def fit_scores(fd,fp,gain,family):
    # This interface deliberately receives no probe outcomes.
    vec=DictVectorizer();xd=vec.fit_transform(fd);xp=vec.transform(fp)
    sc=StandardScaler(with_mean=False);xd=sc.fit_transform(xd);xp=sc.transform(xp)
    if family=='ridge_gain':
        m=Ridge(alpha=10.,solver='lsqr').fit(xd,gain)
        return m.predict(xd),m.predict(xp)
    target=(gain if family=='logistic_gain' else (gain==1).astype(int))
    m=LogisticRegression(C=1.,max_iter=2000,random_state=42).fit(xd,target)
    def score(x):
        probs=m.predict_proba(x)
        if family=='logistic_gain': return probs@np.asarray(m.classes_,dtype=float)
        return probs[:,list(m.classes_).index(1)]
    return score(xd),score(xp)

def features(rows,mini,tfidf,tfidf_score,mini_score,augmented):
    st=np.sort(tfidf_score,axis=1);sm=np.sort(mini_score,axis=1)
    vals=[]
    for i,r in enumerate(rows):
        f=dict(mini_label=str(mini[i]),tfidf_label=str(tfidf[i]),cheap_agree=float(mini[i]==tfidf[i]),
            log_chars=math.log1p(len(r['text'])),log_words=math.log1p(len(r['text'].split())),
            tfidf_top=float(st[i,-1]),tfidf_margin=float(st[i,-1]-st[i,-2]))
        if augmented: f.update(minilm_top=float(sm[i,-1]),minilm_margin=float(sm[i,-1]-sm[i,-2]),minilm_score_std=float(np.std(mini_score[i])))
        vals.append(f)
    return vals

def recover(parent,model_dir,out):
    import torch,transformers,tokenizers
    from transformers import AutoTokenizer,AutoModel
    torch.set_num_threads(4)
    with zipfile.ZipFile(parent) as z:
        data=json.loads(z.read('banking77_transfer_v1/data.json'))
        plans=json.loads(z.read('banking77_transfer_v1/manifests.json'))
        cpu=json.loads(z.read('banking77_transfer_v1/cpu_results.json'))
        cfg=json.loads(z.read('banking77_transfer_v1/prepared.json'))['config']
    assert cfg['encoder_revision']==REVISION and cfg['encoder_max_tokens']==256
    rows=data['reference']+data['development']+data['probe']
    ids=np.asarray([row_id(r) for r in rows]);assert len(set(ids.tolist()))==len(rows)
    hashes={p.name:sha(p) for p in sorted(model_dir.iterdir()) if p.is_file()}
    identity=dict(parent_sha256=sha(parent),encoder_revision=REVISION,local_model_files=hashes,
        max_length=256,pooling='attention-mask weighted mean, L2 normalized',dtype='float32',batch_size=64)
    cache=out/'embeddings.npz';identity_path=out/'embedding_identity.json'
    if cache.exists():
        assert json.loads(identity_path.read_text())==identity,'Cache identity changed; preserve it and use a new output directory.'
        with np.load(cache,allow_pickle=False) as f:
            np.testing.assert_array_equal(ids,f['row_ids']);emb=f['embeddings'].copy()
        stats_path=out/'embedding_stats.json'
        if stats_path.exists():stats=json.loads(stats_path.read_text())
        else:
            previous=json.loads((out/'recovery.json').read_text())
            stats=dict(encoder_seconds=previous['encoder_seconds'],truncated=previous['truncated'])
            dump(stats_path,stats)
        truncated=stats['truncated'];seconds=stats['encoder_seconds'];cache_used=True
    else:
        tok=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
        model=AutoModel.from_pretrained(model_dir,local_files_only=True).to('cpu').eval()
        vectors=[];truncated=0;start=time.perf_counter()
        with torch.inference_mode():
            for begin in range(0,len(rows),64):
                text=[r['text'] for r in rows[begin:begin+64]]
                lengths=[len(x) for x in tok(text,truncation=False)['input_ids']]
                truncated+=sum(x>256 for x in lengths)
                batch=tok(text,padding=True,truncation=True,max_length=256,return_tensors='pt')
                hidden=model(**batch).last_hidden_state
                mask=batch['attention_mask'].unsqueeze(-1).to(hidden.dtype)
                v=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
                vectors.append(torch.nn.functional.normalize(v,p=2,dim=1).numpy())
                if begin==0 or (begin//64+1)%15==0:
                    print('CPU encoded',min(begin+64,len(rows)),'/',len(rows),flush=True)
        emb=np.concatenate(vectors);seconds=time.perf_counter()-start;cache_used=False
        np.savez_compressed(cache,embeddings=emb,row_ids=ids);dump(identity_path,identity)
        dump(out/'embedding_stats.json',dict(encoder_seconds=seconds,truncated=truncated))
    assert emb.shape==(9999,384) and np.isfinite(emb).all()
    np.testing.assert_allclose(np.linalg.norm(emb,axis=1),1.,rtol=1e-5,atol=1e-5)
    nref=len(data['reference']);sem=emb[:nref];ev=emb[nref:];labels=data['labels']
    source_y=np.array([r['category'] for r in data['reference']]);all_scores={};verification=[]
    for p in plans:
        ix=np.array(p['indices'])
        proto=np.stack([sem[ix[source_y[ix]==label]].mean(0) for label in labels])
        proto/=np.maximum(np.linalg.norm(proto,axis=1,keepdims=True),1e-12)
        scores=ev@proto.T;prediction=np.array(labels)[scores.argmax(1)]
        saved=next(x['predictions'] for x in cpu if x['subset']==p['id'] and x['consumer']=='minilm_prototype')
        matches=int(np.sum(prediction==saved));verification.append(dict(subset=p['id'],matches=matches,total=len(saved)))
        assert matches==len(saved),f'MiniLM prediction mismatch for {p["id"]}: {matches}/{len(saved)}; STOP'
        all_scores[p['id']]=scores
    assert all(np.max(np.abs(x))<=1.00001 for x in all_scores.values())
    np.savez_compressed(out/'cosine_scores.npz',**all_scores,row_ids=ids[nref:],labels=np.array(labels))
    dump(out/'recovery.json',dict(identity=identity,cache_used=cache_used,encoded_rows=len(rows),
        encoder_seconds=seconds,truncated=truncated,verification=verification,
        versions=dict(python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,tokenizers=tokenizers.__version__),
        score_note='Cosine similarities and margins are not calibrated correctness probabilities.'))
    return data,plans,cpu,all_scores

def read_llm(z,root,run,split,rows):
    records=[json.loads(x) for x in z.read(f'{root}/runs/{run}/epoch_4/{split}_constrained.jsonl').splitlines()]
    assert len(records)==len(rows)
    for a,b in zip(records,rows):
        assert a['row_id']==row_id(b) and a['target']==b['category'],'LoRA/data alignment mismatch'
        assert a['exact']==(a['prediction']==b['category'])
    return np.array([x['prediction'] for x in records])

def analyse(data,plans,cpu,all_scores,continuation,out):
    import sklearn,scipy
    rows=data['development']+data['probe'];nd=len(data['development']);gold=np.array([r['category'] for r in rows]);labels=np.array(data['labels'])
    result=[];replay=[];score_rows=[];fitted=[]
    with zipfile.ZipFile(continuation) as z:
        for method in ('random','lexical','semantic'):
            subset='b1_'+method;plan=next(p for p in plans if p['id']==subset);ix=plan['indices']
            train=[data['reference'][i] for i in ix]
            clf=Pipeline([('features',FeatureUnion([
                ('word',TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)),
                ('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True))])),
                ('classifier',LinearSVC(C=1.,random_state=42,dual='auto',max_iter=10000))])
            clf.fit([r['text'] for r in train],[r['category'] for r in train])
            ts=clf.decision_function([r['text'] for r in rows]);tp=clf.predict([r['text'] for r in rows])
            saved=np.array(next(x['predictions'] for x in cpu if x['subset']==subset and x['consumer']=='tfidf'))
            assert np.array_equal(tp,saved),'TF-IDF replay mismatch; STOP'
            replay.append(dict(subset=subset,matches=len(tp),total=len(tp)))
            ms=all_scores[subset];mp=labels[ms.argmax(1)];bc=mp==gold;tc=tp==gold
            order=np.sort(ms,axis=1);margin=order[:,-1]-order[:,-2]
            for i,r in enumerate(rows):
                score_rows.append(dict(subset=subset,row_id=row_id(r),split='development' if i<nd else 'probe',
                    prediction=mp[i],top_similarity=float(order[i,-1]),margin=float(margin[i]),score_std=float(ms[i].std())))
            fsets={name:features(rows,mp,tp,ts,ms,aug) for name,aug in [('baseline',False),('plus_minilm',True)]}
            for name,f in fsets.items():
                sd,sp=fit_scores(f[:nd],f[nd:],(tc.astype(float)-bc.astype(float))[:nd],'ridge_gain')
                route=sp>0;actual=np.where(route,tc[nd:],bc[nd:])
                result.append(dict(method=method,seed='none',features=name,family='cheap_only_switch',policy='positive',
                    threshold=0.,route_fraction=0.,cheap_switch_fraction=float(np.mean(route)),
                    macro_accuracy=macro(actual,gold[nd:]),baseline_macro=macro(bc[nd:],gold[nd:]),
                    gain_pp=100*(macro(actual,gold[nd:])-macro(bc[nd:],gold[nd:])),
                    rescued=int(np.sum(route&~bc[nd:]&tc[nd:])),harmed=int(np.sum(route&bc[nd:]&~tc[nd:]))))
            for seed in (17,42):
                run=f'{subset}_s{seed}'
                lp=np.concatenate([read_llm(z,'banking77_continuation_v1',run,'development',data['development']),
                    read_llm(z,'banking77_continuation_v1',run,'probe',data['probe'])])
                lc=lp==gold;gain=lc.astype(float)-bc.astype(float)
                policies=[]
                for name,f in fsets.items():
                    for family in ('ridge_gain','logistic_gain','error_logistic'):
                        target=(~bc[:nd]).astype(int) if family=='error_logistic' else gain[:nd]
                        # error_logistic internally accepts binary target represented as 0/1.
                        sd,sp=fit_scores(f[:nd],f[nd:],target,family)
                        fitted.append(dict(method=method,seed=seed,features=name,family=family,
                            dev_score=sd,probe_score=sp))
                        if family!='error_logistic': policies.append((name,family,'positive',0.,sp>0))
                        for q in (.10,.25):
                            threshold=float(np.quantile(sd,1-q))
                            policies.append((name,family,f'dev_top_{int(q*100)}pct',threshold,sp>threshold))
                for q in (.10,.25):
                    threshold=float(np.quantile(margin[:nd],q))
                    policies.append(('plus_minilm','low_margin',f'dev_low_{int(q*100)}pct',threshold,margin[nd:]<threshold))
                for name,family,policy,threshold,route in policies:
                    actual=np.where(route,lc[nd:],bc[nd:]);g=gold[nd:]
                    result.append(dict(method=method,seed=seed,features=name,family=family,policy=policy,
                        threshold=threshold,route_fraction=float(np.mean(route)),cheap_switch_fraction=0.,
                        macro_accuracy=macro(actual,g),baseline_macro=macro(bc[nd:],g),
                        gain_pp=100*(macro(actual,g)-macro(bc[nd:],g)),
                        rescued=int(np.sum(route&~bc[nd:]&lc[nd:])),harmed=int(np.sum(route&bc[nd:]&~lc[nd:]))))
    write_csv(out/'gate_results.csv',result);write_csv(out/'tfidf_verification.csv',replay);write_csv(out/'minilm_confidence_scores.csv',score_rows)
    arrays={}
    for a in fitted:
        key=f'{a["method"]}_s{a["seed"]}_{a["features"]}_{a["family"]}'
        arrays[key+'_dev']=a['dev_score'];arrays[key+'_probe']=a['probe_score']
    np.savez_compressed(out/'gate_score_traces.npz',**arrays)
    summary=[]
    for key in dict.fromkeys((r['features'],r['family'],r['policy']) for r in result):
        rr=[r for r in result if (r['features'],r['family'],r['policy'])==key]
        summary.append(dict(features=key[0],family=key[1],policy=key[2],conditions=len(rr),
            mean_gain_pp=float(np.mean([r['gain_pp'] for r in rr])),min_gain_pp=min(r['gain_pp'] for r in rr),max_gain_pp=max(r['gain_pp'] for r in rr),
            positive_conditions=sum(r['gain_pp']>1e-8 for r in rr),mean_route_fraction=float(np.mean([r['route_fraction'] for r in rr])),
            mean_macro_accuracy=float(np.mean([r['macro_accuracy'] for r in rr]))))
    pairs=[]
    for r in result:
        if r['features']!='plus_minilm':continue
        b=next((b for b in result if b['features']=='baseline' and all(b[k]==r[k] for k in ['method','seed','family','policy'])),None)
        if b:pairs.append(dict(method=r['method'],seed=r['seed'],family=r['family'],policy=r['policy'],
            gain_without_minilm_pp=b['gain_pp'],gain_with_minilm_pp=r['gain_pp'],feature_effect_pp=r['gain_pp']-b['gain_pp']))
    write_csv(out/'paired_feature_effects.csv',pairs)
    payload=dict(status='fixed-plan retrospective exploratory CPU baseline completion',new_lora_inference=False,gpu_used=False,
        unique_development=nd,unique_probe=len(rows)-nd,gate_rows=len(result),summary=summary,
        versions=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
        limitations=['Same historical probe informed previous exploration; no confirmatory claim.',
            'Three subset policies and two optimizer seeds share one task and evaluation panel.',
            'Cosine scores are not calibrated probabilities; SVM scores are margins.',
            'No probe-tuned hyperparameters or thresholds; actual call rates vary.',
            'No latency or GPU-cost reduction measured; routing fractions are not speedups.',
            'Cheap-only switch and LLM gate are independent alternatives, not a stacked policy.'])
    dump(out/'analysis_summary.json',payload)
    print(json.dumps(payload,indent=2),flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('--parent',type=Path,required=True);a.add_argument('--continuation',type=Path,required=True);a.add_argument('--model-dir',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    args=a.parse_args();args.out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    data,plans,cpu,scores=recover(args.parent,args.model_dir,args.out)
    analyse(data,plans,cpu,scores,args.continuation,args.out)
    dump(args.out/'run_metadata.json',dict(total_seconds=time.perf_counter()-start,parent_sha256=sha(args.parent),
        continuation_sha256=sha(args.continuation),source_sha256=sha(__file__),plan_sha256=sha(Path(__file__).parent/'ANALYSIS_PLAN.md')))

if __name__=='__main__':main()
