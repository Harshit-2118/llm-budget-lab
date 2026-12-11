"""CPU feasibility probe: can old checkpoint flips guide router-refresh queries?
Uses recorded epoch-1/2 development outcomes as historical information; reveals
only budgeted epoch-4 development outcomes to update each gate. Not a new method
claim. Historical inference cost is a shared prerequisite, not free acquisition.
"""
import argparse,json,time,zipfile
from pathlib import Path
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import Ridge
from analyse_residuals import feature_rows,load_lines,validate,macro,write_csv
from router_refresh_replay import query_order,refreshed_scores

def main(parent,continuation,out):
    start=time.perf_counter();out.mkdir(parents=True,exist_ok=True);rs=[];checks=0
    with zipfile.ZipFile(parent) as p,zipfile.ZipFile(continuation) as c:
        d=json.loads(p.read('banking77_transfer_v1/data.json'));cpu=json.loads(p.read('banking77_transfer_v1/cpu_results.json'))
        rows=d['development']+d['probe'];nd=len(d['development']);gold=np.array([r['category'] for r in rows])
        for method in ('random','lexical','semantic'):
            subset='b1_'+method
            base=np.array(next(x['predictions'] for x in cpu if x['subset']==subset and x['consumer']=='minilm_prototype'))
            other=np.array(next(x['predictions'] for x in cpu if x['subset']==subset and x['consumer']=='tfidf'))
            bc=base==gold;f=feature_rows(rows,base,other);v=DictVectorizer();xd=v.fit_transform(f[:nd]);xp=v.transform(f[nd:])
            for seed in (17,42):
                run=f'{subset}_s{seed}';history={}
                for e in (1,2,4):
                    lines=load_lines(c,f'banking77_continuation_v1/runs/{run}/epoch_{e}/development_constrained.jsonl');validate(lines,d['development'])
                    history[e]=np.array([x['prediction'] for x in lines])==gold[:nd]
                probe=load_lines(c,f'banking77_continuation_v1/runs/{run}/epoch_4/probe_constrained.jsonl');validate(probe,d['probe'])
                lc=np.array([x['prediction'] for x in probe])==gold[nd:]
                old=history[2].astype(float)-bc[:nd];new=history[4].astype(float)-bc[:nd]
                model=Ridge(alpha=10.,solver='lsqr').fit(xd,old);sd=model.predict(xd)
                def record(policy,budget,repeat,sp):
                    route=sp>0;actual=np.where(route,lc,bc[nd:]);g=gold[nd:]
                    rs.append(dict(method=method,optimizer_seed=seed,policy=policy,budget=budget,repeat=repeat,
                        gain_pp=100*(macro(actual,g)-macro(bc[nd:],g)),route_fraction=float(np.mean(route))))
                record('frozen_epoch2_router',0,-1,model.predict(xp))
                record('full_epoch4_refit',nd,-1,Ridge(alpha=10.,solver='lsqr').fit(xd,new).predict(xp))
                for repeat in range(20):
                    rnd=np.random.default_rng(9000+repeat).permutation(nd)
                    past_flip=history[1]!=history[2]
                    orders={policy:query_order(policy,sd,base[:nd]!=other[:nd],9000+repeat) for policy in ('uniform','boundary')}
                    orders['past_correctness_flip']=rnd[np.argsort(~past_flip[rnd],kind='stable')]
                    # All ordering inputs stop at epoch 2: no epoch-4 outcome access.
                    for policy,order in orders.items():
                        for b in (16,32,64):
                            ix=order[:b];sp=refreshed_scores(xd,xp,old,new,model,ix)
                            if repeat==0:
                                fake=new.copy();fake[np.setdiff1d(np.arange(nd),ix)]=100
                                assert np.array_equal(sp,refreshed_scores(xd,xp,old,fake,model,ix));checks+=1
                            record(policy,b,repeat,sp)
    write_csv(out/'history_refresh_runs.csv',rs)
    agg=[]
    for policy,b in dict.fromkeys((x['policy'],x['budget']) for x in rs):
        vals=[x for x in rs if (x['policy'],x['budget'])==(policy,b)]
        agg.append(dict(policy=policy,budget=b,conditions=len(vals),mean_gain_pp=float(np.mean([x['gain_pp'] for x in vals])),
            mean_route_fraction=float(np.mean([x['route_fraction'] for x in vals]))))
    payload=dict(status='post-screen exploratory feasibility probe; historical outcomes reused',rows=len(rs),aggregate=agg,
        hidden_future_label_checks=checks,seconds=time.perf_counter()-start,gpu_used=False,new_llm_calls=0,
        limitations=['One task, one subset block, two optimizer seeds; repeated query seeds are not new independent experiments.',
            'Sparse-feature ridge gates; no MiniLM confidence or new model inference.',
            'Epoch-1/2 inference over the historical panel is assumed already paid and available to every policy.',
            'An unchanged historical panel is a restriction; this is not new-traffic zero-history transfer.',
            'Query policies and ridge corrections are baselines; novelty remains unestablished.'])
    (out/'history_refresh_summary.json').write_text(json.dumps(payload,indent=2));print(json.dumps(payload,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--parent',type=Path,required=True);a.add_argument('--continuation',type=Path,required=True);a.add_argument('--out',type=Path,required=True);main(**vars(a.parse_args()))
