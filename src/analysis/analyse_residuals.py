"""Offline exploratory analysis of saved Lab07/08 outputs; no model inference.

Requires numpy/scipy/scikit-learn. Does not extract or deserialize checkpoints.
CPU gates use ONLY cheap predictions, text length and cheap-model agreement.
Development labels fit gates; historical probe labels are evaluation-only.
This is retrospective exploration, not a new method or confirmatory experiment.
"""
import argparse, collections, csv, hashlib, json, math, time, zipfile
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge

METHODS = ('random', 'lexical', 'semantic')
SEEDS = (17, 42)

def rid(row):
    return hashlib.sha256(' '.join(row['text'].casefold().split()).encode()).hexdigest()

def macro(correct, gold):
    groups = collections.defaultdict(list)
    for c,g in zip(correct,gold): groups[g].append(float(c))
    return sum(sum(v)/len(v) for v in groups.values())/len(groups)

def validate(records, rows):
    if len(records) != len(rows): raise ValueError('row count mismatch')
    for p,r in zip(records,rows):
        if p['row_id'] != rid(r) or p['target'] != r['category']:
            raise ValueError('prediction/data alignment mismatch')
        if p['exact'] != (p['prediction'] == r['category']):
            raise ValueError('saved correctness mismatch')

def load_lines(z, path):
    return [json.loads(x) for x in z.read(path).splitlines()]

def feature_rows(rows, base, other):
    # Neither LLM outputs nor gold labels enter these features.
    return [dict(base=p, other=q, cheap_agree=float(p==q),
                 log_chars=math.log1p(len(r['text'])),
                 log_words=math.log1p(len(r['text'].split())))
            for r,p,q in zip(rows,base,other)]

def write_csv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main(parent, continuation, out):
    t=time.perf_counter();out.mkdir(parents=True,exist_ok=True)
    pair_rows=[]; gate_rows=[]; intent_rows=[]; transitions=[]; fixture=[]
    with zipfile.ZipFile(parent) as p, zipfile.ZipFile(continuation) as c:
        data=json.loads(p.read('banking77_transfer_v1/data.json'))
        cpu=json.loads(p.read('banking77_transfer_v1/cpu_results.json'))
        rows=data['development']+data['probe']; ndev=len(data['development'])
        gold=np.array([r['category'] for r in rows]);labels=data['labels']
        assert len(set(rid(r) for r in rows))==len(rows)
        for method in METHODS:
            subset='b1_'+method
            cpus={x['consumer']:x for x in cpu if x['subset']==subset}
            for x in cpus.values():
                assert len(x['predictions'])==len(rows)
                for split,sl in [('development',slice(0,ndev)),('probe',slice(ndev,None))]:
                    score=macro(np.array(x['predictions'])[sl]==gold[sl],gold[sl])
                    assert abs(score-x[split]['macro_accuracy'])<1e-12
            for seed in SEEDS:
                run=f'{subset}_s{seed}'
                probe1=load_lines(p,f'banking77_transfer_v1/runs/{run}/probe_constrained.jsonl')
                validate(probe1,data['probe'])
                pred_epochs={}
                for epoch in (1,4):
                    dev=load_lines(c,f'banking77_continuation_v1/runs/{run}/epoch_{epoch}/development_constrained.jsonl')
                    probe=probe1 if epoch==1 else load_lines(c,f'banking77_continuation_v1/runs/{run}/epoch_4/probe_constrained.jsonl')
                    validate(dev,data['development']);validate(probe,data['probe'])
                    pred=np.array([r['prediction'] for r in dev+probe]);pred_epochs[epoch]=pred
                    llm=pred==gold
                    for consumer,b in cpus.items():
                        base=np.array(b['predictions']); bc=base==gold
                        other=next(np.array(x['predictions']) for k,x in cpus.items() if k!=consumer)
                        for split,sl in [('development',slice(0,ndev)),('probe',slice(ndev,None))]:
                            B=bc[sl];L=llm[sl];g=gold[sl]
                            both=int(np.sum(B&L));rescue=int(np.sum(~B&L));harm=int(np.sum(B&~L));neither=int(np.sum(~B&~L))
                            pair_rows.append(dict(method=method,seed=seed,epoch=epoch,consumer=consumer,split=split,
                                n=len(g),both_correct=both,llm_only=rescue,cheap_only=harm,both_wrong=neither,
                                cheap_micro=float(np.mean(B)),llm_micro=float(np.mean(L)),
                                cheap_macro=macro(B,g),llm_macro=macro(L,g),oracle_macro=macro(B|L,g),
                                oracle_gain_pp=100*(macro(B|L,g)-macro(B,g)),
                                rescue_fraction_of_cheap_errors=rescue/max(1,rescue+neither)))
                        feats=feature_rows(rows,base,other)
                        vec=DictVectorizer(sparse=True)
                        Xdev=vec.fit_transform(feats[:ndev]);Xp=vec.transform(feats[ndev:])
                        gain=llm.astype(float)-bc.astype(float)
                        reg=Ridge(alpha=10.,solver='lsqr').fit(Xdev,gain[:ndev])
                        sd=reg.predict(Xdev);sp=reg.predict(Xp)
                        # Frozen zero threshold: query only when predicted gain is positive.
                        # Also freeze development-selected quantiles; probe routing rate can drift.
                        thresholds=[('positive_gain',0.)]+[(f'dev_top_{int(q*100)}pct',float(np.quantile(sd,1-q))) for q in (.10,.25,.50)]
                        for policy,threshold in thresholds:
                            route=sp>threshold
                            B=bc[ndev:];L=llm[ndev:];g=gold[ndev:]
                            routed=np.where(route,L,B)
                            gate_rows.append(dict(method=method,seed=seed,epoch=epoch,consumer=consumer,policy=policy,
                                threshold=threshold,probe_route_fraction=float(np.mean(route)),
                                cheap_macro=macro(B,g),routed_macro=macro(routed,g),
                                gain_pp=100*(macro(routed,g)-macro(B,g)),
                                rescued=int(np.sum(route&~B&L)),harmed=int(np.sum(route&B&~L)),
                                expected_random_route_macro=macro(B,g)+float(np.mean(route))*(macro(L,g)-macro(B,g))))
                        if epoch==4:
                            for label in labels:
                                ix=gold[ndev:]==label;B=bc[ndev:][ix];L=llm[ndev:][ix]
                                intent_rows.append(dict(method=method,seed=seed,consumer=consumer,label=label,n=int(ix.sum()),
                                    cheap_only=int(np.sum(B&~L)),llm_only=int(np.sum(~B&L)),both_wrong=int(np.sum(~B&~L))))
                a=pred_epochs[1][ndev:]==gold[ndev:];b=pred_epochs[4][ndev:]==gold[ndev:]
                transitions.append(dict(method=method,seed=seed,n=len(a),wrong_to_right=int(np.sum(~a&b)),
                    right_to_wrong=int(np.sum(a&~b)),both_correct=int(np.sum(a&b)),both_wrong=int(np.sum(~a&~b))))
                fixture.append(dict(run=run,dev_feature_count=len(feats[:ndev]),probe_count=len(feats[ndev:])))
    for name,values in [('paired_outcomes.csv',pair_rows),('cpu_gate_results.csv',gate_rows),('per_intent_residuals.csv',intent_rows),('epoch_transitions.csv',transitions)]:
        write_csv(out/name,values)
    summaries=[]
    for consumer in ('tfidf','minilm_prototype'):
        for epoch in (1,4):
            ps=[r for r in pair_rows if r['consumer']==consumer and r['epoch']==epoch and r['split']=='probe']
            gs=[r for r in gate_rows if r['consumer']==consumer and r['epoch']==epoch and r['policy']=='positive_gain']
            summaries.append(dict(consumer=consumer,epoch=epoch,n_fits=len(ps),
                cheap_macro_mean=float(np.mean([x['cheap_macro'] for x in ps])),
                llm_macro_mean=float(np.mean([x['llm_macro'] for x in ps])),
                oracle_gain_pp_mean=float(np.mean([x['oracle_gain_pp'] for x in ps])),
                gate_gain_pp_mean=float(np.mean([x['gain_pp'] for x in gs])),
                gate_route_fraction_mean=float(np.mean([x['probe_route_fraction'] for x in gs])),
                gate_gains_pp=[x['gain_pp'] for x in gs]))
    result=dict(status='retrospective exploratory CPU diagnostic; no new LLM inference or novel-method claim',
        input_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in [parent,continuation]},
        counts=dict(paired_rows=len(pair_rows),gate_rows=len(gate_rows),intent_rows=len(intent_rows),unique_development=ndev,unique_probe=len(rows)-ndev),
        summaries=summaries,seconds=time.perf_counter()-t,
        limitations=['One selection block, two optimizer seeds; queries reused across runs.',
          'Oracle chooses with gold labels and is not deployable.',
          'Gate features exclude LLM outputs and gold labels, but dataset already informed past exploration.',
          'Ridge alpha and feature design fixed for this diagnostic; no claim exhaustive router tuning.',
          'Route fraction is not GPU time or energy; timings not measured.',
          'No probability traces, new checkpoint inference or official test use.'])
    (out/'analysis_summary.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--parent',type=Path,required=True);ap.add_argument('--continuation',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();main(args.parent,args.continuation,args.out)
