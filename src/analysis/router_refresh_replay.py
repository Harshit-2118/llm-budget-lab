"""Budgeted offline refresh replay after epoch-1 -> epoch-4 fallback update.

Queries use only source-router scores and cheap-model predictions. Revealed
epoch-4 DEVELOPMENT correctness is charged to the refresh budget. Historical
probe correctness is evaluation-only. No new LLM calls: all outputs pre-exist.
This is a retrospective feasibility screen, not a novel algorithm.
"""
import argparse, collections, json, time, zipfile
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from analyse_residuals import macro, feature_rows, load_lines, validate, write_csv

def query_order(policy, source_scores, cheap_disagree, seed):
    rng=np.random.default_rng(seed);order=rng.permutation(len(source_scores))
    if policy=='uniform': return order
    if policy=='boundary': return order[np.argsort(np.abs(source_scores[order]),kind='stable')]
    if policy=='cheap_disagreement': return order[np.argsort(~cheap_disagree[order],kind='stable')]
    raise ValueError(policy)

def refreshed_scores(xd,xp,old_gain,new_gain,old_model,selected):
    # Only selected labels can enter the fit. Stale labels are not relabelled as current.
    delta=(new_gain[selected]-old_gain[selected])
    correction=Ridge(alpha=10.,solver='lsqr').fit(xd[selected],delta)
    return old_model.predict(xp)+correction.predict(xp)

def main(parent,continuation,out,repeats=20):
    start=time.perf_counter();out.mkdir(parents=True,exist_ok=True);results=[];trans=[]
    with zipfile.ZipFile(parent) as p,zipfile.ZipFile(continuation) as c:
        data=json.loads(p.read('banking77_transfer_v1/data.json'));cpu=json.loads(p.read('banking77_transfer_v1/cpu_results.json'))
        rows=data['development']+data['probe'];nd=len(data['development']);gold=np.array([r['category'] for r in rows])
        for method in ('random','lexical','semantic'):
            subset='b1_'+method
            base=np.array(next(x['predictions'] for x in cpu if x['subset']==subset and x['consumer']=='minilm_prototype'))
            other=np.array(next(x['predictions'] for x in cpu if x['subset']==subset and x['consumer']=='tfidf'))
            bc=base==gold;feats=feature_rows(rows,base,other);vec=DictVectorizer()
            xd=vec.fit_transform(feats[:nd]);xp=vec.transform(feats[nd:]);disagree=base[:nd]!=other[:nd]
            for seed in (17,42):
                run=f'{subset}_s{seed}';pred={}
                for epoch in (1,4):
                    dev=load_lines(c,f'banking77_continuation_v1/runs/{run}/epoch_{epoch}/development_constrained.jsonl')
                    probe=load_lines(p,f'banking77_transfer_v1/runs/{run}/probe_constrained.jsonl') if epoch==1 else load_lines(c,f'banking77_continuation_v1/runs/{run}/epoch_4/probe_constrained.jsonl')
                    validate(dev,data['development']);validate(probe,data['probe'])
                    pred[epoch]=np.array([r['prediction'] for r in dev+probe])==gold
                old=(pred[1].astype(float)-bc.astype(float))[:nd]
                new=(pred[4].astype(float)-bc.astype(float))[:nd]
                source=Ridge(alpha=10.,solver='lsqr').fit(xd,old);sd=source.predict(xd)
                def record(policy,score,budget,repeat):
                    route=score>0;g=gold[nd:];actual=np.where(route,pred[4][nd:],bc[nd:])
                    results.append(dict(method=method,optimizer_seed=seed,policy=policy,budget=budget,repeat=repeat,
                        gain_over_minilm_pp=100*(macro(actual,g)-macro(bc[nd:],g)),route_fraction=float(np.mean(route))))
                record('frozen_epoch1_router',source.predict(xp),0,-1)
                record('full_epoch4_refit',Ridge(alpha=10.,solver='lsqr').fit(xd,new).predict(xp),nd,-1)
                record('full_delta_refit',refreshed_scores(xd,xp,old,new,source,np.arange(nd)),nd,-1)
                trans.append(dict(method=method,optimizer_seed=seed,development_changed_correctness=int(np.sum(old!=new)),
                    development_wrong_to_right=int(np.sum(pred[4][:nd]&~pred[1][:nd])),
                    development_right_to_wrong=int(np.sum(~pred[4][:nd]&pred[1][:nd]))))
                for repeat in range(repeats):
                    for policy in ('uniform','boundary','cheap_disagreement'):
                        order=query_order(policy,sd,disagree,9000+repeat)
                        assert len(set(order.tolist()))==nd
                        for budget in (16,32,64):
                            sel=order[:budget]
                            scores=refreshed_scores(xd,xp,old,new,source,sel)
                            # A future-label change outside the purchased set must have no effect.
                            if repeat==0:
                                fake=new.copy();fake[np.setdiff1d(np.arange(nd),sel)]=1000
                                assert np.array_equal(scores,refreshed_scores(xd,xp,old,fake,source,sel))
                            record(policy,scores,budget,repeat)
    write_csv(out/'router_refresh_runs.csv',results);write_csv(out/'router_refresh_transitions.csv',trans)
    aggregate=[]
    for key in dict.fromkeys((r['policy'],r['budget']) for r in results):
        rs=[r for r in results if (r['policy'],r['budget'])==key]
        aggregate.append(dict(policy=key[0],budget=key[1],conditions=len(rs),
            mean_gain_over_minilm_pp=float(np.mean([r['gain_over_minilm_pp'] for r in rs])),
            mean_route_fraction=float(np.mean([r['route_fraction'] for r in rs])),
            percentiles_over_reused_conditions=[float(x) for x in np.percentile([r['gain_over_minilm_pp'] for r in rs],[10,50,90])]))
    payload=dict(status='adaptive retrospective replay; no novelty or population significance claim',
        n_repeats=repeats,n_rows=len(results),unique_development=385,unique_probe=2246,
        new_llm_calls=0,gpu_used=False,aggregate=aggregate,seconds=time.perf_counter()-start,
        limitations=['Refresh outputs were previously collected; budgets simulate future inference expenses, not newly measured costs.',
            '20 refresh seeds are not 20 new datasets or independent task replications.',
            'This follow-up was chosen after static-gate exploration; all probe findings are exploratory.',
            'No new epoch-4 labels outside selected development indices enter each correction fit.',
            'Three simple query policies and ridge corrections are baselines, not inventions.',
            'No threshold tuning on probe; fixed positive-gain rule.',
            'Sparse features omit MiniLM confidence; negative results do not rule out richer routers.'])
    (out/'router_refresh_summary.json').write_text(json.dumps(payload,indent=2));print(json.dumps(payload,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--parent',type=Path,required=True);a.add_argument('--continuation',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--repeats',type=int,default=20)
    main(**vars(a.parse_args()))
