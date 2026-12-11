"""Adaptive CPU follow-up using reconstructed TF-IDF margins (not probabilities).
Requires original archives and analyse_residuals.py. Historical probe remains
evaluation-only in code; the study is retrospective exploratory overall.
"""
import argparse, json, time, zipfile, collections
from pathlib import Path
import numpy as np
from sklearn.pipeline import Pipeline,FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import Ridge, LogisticRegression
from analyse_residuals import macro,load_lines,validate,feature_rows,write_csv

def main(parent,continuation,out):
    started=time.perf_counter();out.mkdir(parents=True,exist_ok=True)
    result=[];replay=[];probe_policy_hashes=[]
    with zipfile.ZipFile(parent) as p,zipfile.ZipFile(continuation) as c:
        data=json.loads(p.read('banking77_transfer_v1/data.json'))
        plans=json.loads(p.read('banking77_transfer_v1/manifests.json'))
        saved=json.loads(p.read('banking77_transfer_v1/cpu_results.json'))
        rows=data['development']+data['probe'];nd=len(data['development'])
        gold=np.array([r['category'] for r in rows]);xx=[r['text'] for r in rows]
        for method in ('random','lexical','semantic'):
            subset='b1_'+method;plan=next(x for x in plans if x['id']==subset)
            train=[data['reference'][i] for i in plan['indices']]
            clf=Pipeline([('features',FeatureUnion([
                ('word',TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True)),
                ('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),sublinear_tf=True))])),
                ('classifier',LinearSVC(C=1.,random_state=42,dual='auto',max_iter=10000))])
            clf.fit([r['text'] for r in train],[r['category'] for r in train])
            score=clf.decision_function(xx);pred=clf.predict(xx)
            expected=next(x['predictions'] for x in saved if x['subset']==subset and x['consumer']=='tfidf')
            match=int(np.sum(pred==np.array(expected)))
            replay.append(dict(subset=subset,matches=match,n=len(pred),maximum_iterations=int(max(clf[-1].n_iter_,1))))
            if match!=len(pred): raise ValueError('TF-IDF replay predictions differ; do not silently substitute')
            base=np.array(next(x['predictions'] for x in saved if x['subset']==subset and x['consumer']=='minilm_prototype'))
            sorted_scores=np.sort(score,axis=1)
            top=sorted_scores[:,-1];margin=top-sorted_scores[:,-2]
            feats=feature_rows(rows,base,pred)
            for f,a,b in zip(feats,top,margin):f.update(tfidf_top=float(a),tfidf_margin=float(b))
            vec=DictVectorizer();xd=vec.fit_transform(feats[:nd]);xp=vec.transform(feats[nd:])
            bc=base==gold;tc=pred==gold
            # Independent cheap alternative: switch MiniLM -> TF-IDF when predicted gain > 0.
            cheap=Ridge(alpha=10.,solver='lsqr').fit(xd,(tc.astype(float)-bc.astype(float))[:nd])
            cheap_route=cheap.predict(xp)>0;cheap_correct=np.where(cheap_route,tc[nd:],bc[nd:])
            result.append(dict(method=method,seed='none',policy='cheap_only_ridge_switch',route_fraction=float(np.mean(cheap_route)),
                baseline_macro=macro(bc[nd:],gold[nd:]),system_macro=macro(cheap_correct,gold[nd:]),
                gain_pp=100*(macro(cheap_correct,gold[nd:])-macro(bc[nd:],gold[nd:])),llm_calls=0))
            for seed in (17,42):
                dev=load_lines(c,f'banking77_continuation_v1/runs/{subset}_s{seed}/epoch_4/development_constrained.jsonl')
                probe=load_lines(c,f'banking77_continuation_v1/runs/{subset}_s{seed}/epoch_4/probe_constrained.jsonl')
                validate(dev,data['development']);validate(probe,data['probe'])
                lp=np.array([x['prediction'] for x in dev+probe]);lc=lp==gold
                gain=lc.astype(float)-bc.astype(float)
                reg=Ridge(alpha=10.,solver='lsqr').fit(xd,gain[:nd]);sd=reg.predict(xd);sp=reg.predict(xp)
                # Error-only baseline predicts cheap-model failure, not LLM benefit.
                err=LogisticRegression(C=1.,max_iter=1000,random_state=42).fit(xd,(~bc[:nd]).astype(int))
                ed=err.predict_proba(xd)[:,1];ep=err.predict_proba(xp)[:,1]
                policies=[('signed_gain_positive',sp>0),('cheap_disagreement',base[nd:]!=pred[nd:])]
                for q in (.10,.25):
                    policies += [(f'signed_gain_dev_top_{int(q*100)}pct',sp>np.quantile(sd,1-q)),
                        (f'error_only_dev_top_{int(q*100)}pct',ep>np.quantile(ed,1-q)),
                        (f'tfidf_margin_dev_low_{int(q*100)}pct',margin[nd:]<np.quantile(margin[:nd],q))]
                for name,route in policies:
                    routed=np.where(route,lc[nd:],bc[nd:]);g=gold[nd:]
                    result.append(dict(method=method,seed=seed,policy=name,route_fraction=float(np.mean(route)),
                        baseline_macro=macro(bc[nd:],g),system_macro=macro(routed,g),
                        gain_pp=100*(macro(routed,g)-macro(bc[nd:],g)),llm_calls=int(np.sum(route))))
    write_csv(out/'margin_gate_results.csv',result)
    write_csv(out/'tfidf_replay.csv',replay)
    summary=[]
    for policy in dict.fromkeys(x['policy'] for x in result):
        rs=[x for x in result if x['policy']==policy]
        summary.append(dict(policy=policy,n_conditions=len(rs),gain_pp_mean=float(np.mean([x['gain_pp'] for x in rs])),
            gain_pp_min=min(x['gain_pp'] for x in rs),gain_pp_max=max(x['gain_pp'] for x in rs),
            mean_route_fraction=float(np.mean([x['route_fraction'] for x in rs]))))
    payload=dict(status='adaptive follow-up after sparse-feature gate; exploratory',
        new_llm_inference=False,gpu_used=False,tfidf_replay=replay,summary=summary,seconds=time.perf_counter()-started,
        limits=['SVM decision scores are margins, not calibrated probabilities.',
            'All gates fit only 385 development queries; aggregate six runs share the same queries.',
            'Follow-up chosen after sparse gate results; no confirmatory claim.',
            'Quantile thresholds fixed on development; actual probe call rates vary.',
            'Cheap-only switch is compared independently; no double-fit stacked gate.',
            'No wall-clock inference speed or GPU saving measured.'])
    (out/'margin_followup_summary.json').write_text(json.dumps(payload,indent=2));print(json.dumps(payload,indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--parent',type=Path,required=True);a.add_argument('--continuation',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    main(**vars(a.parse_args()))
