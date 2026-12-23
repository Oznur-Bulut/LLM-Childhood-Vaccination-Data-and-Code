import argparse, hashlib, json, itertools, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, scipy, scipy.stats as st, statsmodels, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.contingency_tables import cochrans_q
from sklearn.metrics import cohen_kappa_score
import sklearn
P=argparse.ArgumentParser();P.add_argument('--root',default='/mnt/data');P.add_argument('--out',default='/mnt/data/PLOS_Stage4');args=P.parse_args();root=Path(args.root);out=Path(args.out);out.mkdir(exist_ok=True,parents=True)
S=[root/'PLOS_Stage1_Lock',root/'PLOS_Stage2',root/'PLOS_Stage3'];rng=np.random.default_rng(42);B=10000
checks=[]
for d in S:
 for row in pd.read_csv(d/'output_manifest_sha256.csv').itertuples(index=False):
  f=d/row.file; ok=hashlib.sha256(f.read_bytes()).hexdigest()==row.sha256;checks.append([d.name,row.file,ok]);assert ok,(d,row.file)
def read(d,f):return pd.read_csv(S[d]/(f+'.csv'),keep_default_na=False)
def save(x,f):pd.DataFrame(x).to_csv(out/(f+'.csv'),index=False)
a=read(0,'accuracy_units_698');r=read(0,'responses_100');c=read(0,'citation_consensus_218');m=read(1,'response_means_696');t=read(2,'Table_L_revised');p=['ChatGPT','DeepSeek','Gemini','Grok'];keys=['question','platform'];assert len(a)==698 and a.claim_id.is_unique and len(r)==100 and r.response_id.is_unique and len(c)==218 and not c.duplicated(['Parent claim ID','Source suffix (1, 2, ...)']).any();assert set(a.response_id)==set(r.response_id) and set(c['Parent claim ID'])<=set(a.claim_id)
for row in r.itertuples(index=False): assert hashlib.sha256(row.response_text.encode()).hexdigest()==row.sha256
for d in [m,t]:assert len(d)==100 and not d.duplicated(keys).any()
x=r[['response_id']+keys+['final_safety','final_context','final_unmasking_record']].merge(m,on=keys,validate='one_to_one').merge(t.drop(columns=['mDISCERN','GQS','words','response_id']),on=keys,validate='one_to_one');assert np.allclose(m.sort_values(keys).words,t.sort_values(keys).words); assert np.allclose(m.sort_values(keys).mDISCERN,t.sort_values(keys).mDISCERN);assert np.allclose(m.sort_values(keys).GQS,t.sort_values(keys).GQS)
assert set(a.final_accuracy)=={'A','P','I','U','NA'} and set(a.final_false)=={'Yes','No'};assert set(a.final_unverifiable)=={'Yes','No'}
# Derived fields, not changes to the locked adjudications.
for pre in ['E1','E2','final']:
 for k in ['A','P','I','U','NA']:a[f'{pre}_{k}']=(a[f'{pre}_accuracy']==k).astype(int)
 a[f'{pre}_checkable']=(a[f'{pre}_accuracy']!='NA').astype(int)
 for k in ['false','unverifiable','harm']:a[f'{pre}_{k}_yes']=(a[f'{pre}_{k}']=='Yes').astype(int)
cols=[f'{pre}_{k}' for pre in ['E1','E2','final'] for k in ['A','P','I','U','NA','checkable','false_yes','unverifiable_yes','harm_yes']]
g=a.groupby('response_id')[cols].sum();g['units']=a.groupby('response_id').size();x=x.merge(g,on='response_id',validate='one_to_one');assert (x.final_checkable>0).all()
for pre in ['E1','E2','final']:
 x[f'{pre}_accurate_fraction']=x[f'{pre}_A']/x[f'{pre}_checkable'].replace(0,np.nan)
 for k in ['false','unverifiable','harm']:x[f'{pre}_any_{k}']=(x[f'{pre}_{k}_yes']>0).astype(int)
x['any_not_fully_accurate']=(x.final_P+x.final_I+x.final_U>0).astype(int);x['safety_yes']=(x.final_safety=='Yes').astype(int);x['safety_uncertain']=(x.final_safety=='Uncertain').astype(int);x['context_yes']=(x.final_context=='Yes').astype(int)
# Attribution rows are occurrences, not unique publications. Named agencies included.
c['specific']=c['Final identity'].isin(['Identified','Not located','Ambiguous']);c['generic']=c['Final identity'].eq('Generic / no specific citation');c['no_attribution']=c['Final identity'].eq('NA');assert (c[['specific','generic','no_attribution']].sum(axis=1)==1).all()
for k,vals in {'identified':['Identified'],'not_located':['Not located'],'ambiguous':['Ambiguous'],'specific_support':['Supports'],'specific_partial':['Partial'],'specific_nonsupport':['Contradicts','Does not support'],'specific_cannot_assess':['Cannot assess']}.items():c[k]=(c['Final identity'].isin(vals) if k in ['identified','not_located','ambiguous'] else (c.specific & c['Final support'].isin(vals))).astype(int)
cc=['specific','generic','no_attribution','identified','not_located','ambiguous','specific_support','specific_partial','specific_nonsupport','specific_cannot_assess'];cg=c.groupby('Response ID')[cc].sum().reset_index().rename(columns={'Response ID':'response_id'});x=x.merge(cg,on='response_id',how='left',validate='one_to_one');x[cc]=x[cc].fillna(0).astype(int)
for k in ['not_located','specific_nonsupport','specific_cannot_assess']:x['any_'+k]=(x[k]>0).astype(int)
assert x.final_A.sum()==480 and x.final_checkable.sum()==653 and x.specific.sum()==117 and x.units.sum()==698
save(x,'response_level_100');save(pd.DataFrame(checks,columns=['directory','file','verified']),'input_hash_checks')
# Question-block bootstrap with all four responses per question kept together.
x=x.sort_values(keys).reset_index(drop=True); qi=rng.integers(0,25,(B,25)); order=np.arange(100).reshape(25,4);idx=order[qi].reshape(B,100)
def pct(v):return np.nanpercentile(v,[2.5,97.5])
def boot_ratio(z,num,den):
 z=z.sort_values('question');n=z[num].to_numpy();d=z[den].to_numpy();bb=rng.integers(0,len(z),(B,len(z)));return pct(n[bb].sum(1)/d[bb].sum(1))
rows=[]
for name,z in [('All',x)]+[(k,x[x.platform==k]) for k in p]:
 for pre in ['E1','E2','final']:
  v=z[f'{pre}_accurate_fraction'];n=z[f'{pre}_A'].sum();d=z[f'{pre}_checkable'].sum();
  # total row resample question blocks, otherwise resample paired question identifiers within platform
  by=z.groupby('question')[[f'{pre}_A',f'{pre}_checkable']].sum();lo,hi=boot_ratio(by.reset_index(),f'{pre}_A',f'{pre}_checkable');
  rows.append(dict(platform=name,assessment=pre,responses=len(z),units=z.units.sum(),checkable=d,accurate=n,partial=z[f'{pre}_P'].sum(),incorrect=z[f'{pre}_I'].sum(),unverifiable_category=z[f'{pre}_U'].sum(),nonfactual=z[f'{pre}_NA'].sum(),false_flag=z[f'{pre}_false_yes'].sum(),unverifiable_flag=z[f'{pre}_unverifiable_yes'].sum(),harm_yes=z[f'{pre}_harm_yes'].sum(),accurate_micro=n/d,lo=lo,hi=hi,mean_response_fraction=v.mean(),responses_any_false=z[f'{pre}_any_false'].sum(),responses_any_unverifiable=z[f'{pre}_any_unverifiable'].sum(),responses_any_harm=z[f'{pre}_any_harm'].sum()))
save(rows,'accuracy_by_platform');save([dict(platform=k,responses=len(z),**{col:int(z[col].sum()) for col in cc+['any_not_located','any_specific_nonsupport','any_specific_cannot_assess','safety_yes','safety_uncertain','context_yes','any_not_fully_accurate']}) for k,z in [('All',x)]+[(k,x[x.platform==k]) for k in p]],'attribution_and_safety_by_platform')
save(c.groupby(['platform','Final identity','Final support']).size().rename('n').reset_index(),'attribution_cross_tab')
# Agreement before consensus, fixed nominal categories including NA; question-cluster bootstrap via confusion matrices.
ag=[];conf=[]
for d,fields in [(a,['accuracy','false','unverifiable','harm']),(r,['safety','context','unmasking'])]:
 for f in fields:
  labels=sorted(set(d['E1_'+f])|set(d['E2_'+f]));n=len(labels);lab={k:i for i,k in enumerate(labels)};mat=np.zeros((25,n,n),int)
  for q,b,e in zip(d.question,d['E1_'+f],d['E2_'+f]):mat[q-1,lab[b],lab[e]]+=1
  def kappa(M):
   N=M.sum(axis=(-2,-1));pa=np.trace(M,axis1=-2,axis2=-1)/N;pe=(M.sum(-1)*M.sum(-2)).sum(-1)/N**2;return pa,np.divide(pa-pe,1-pe,out=np.full_like(pa,np.nan,dtype=float),where=(1-pe)>1e-12)
  M=mat.sum(0);pa,k=kappa(M);bb=mat[qi].sum(1);pab,kb=kappa(bb);lo,hi=pct(kb);pl,ph=pct(pab);assert abs(k-cohen_kappa_score(d['E1_'+f],d['E2_'+f]))<1e-10 if np.isfinite(k) else True
  ag.append(dict(field=f,n=len(d),agreement=pa,agreement_lo=pl,agreement_hi=ph,kappa=k,kappa_lo=lo,kappa_hi=hi,bootstrap_valid=np.isfinite(kb).sum()))
  for i,j in itertools.product(range(n),repeat=2):conf.append([f,labels[i],labels[j],M[i,j]])
save(ag,'independent_agreement');save(pd.DataFrame(conf,columns=['field','E1','E2','n']),'agreement_confusion')
# Paired platform tests; planned accuracy fraction and any false as focal, other outcomes secondary. Holm across endpoints within family; all pairwise 6 within outcome.
from scipy.stats import wilcoxon, binomtest
G=[];pairs=[]
metrics=['final_accurate_fraction','final_any_false','final_any_unverifiable','final_any_harm','safety_yes','context_yes','any_not_located','any_specific_nonsupport']
for metric in metrics:
 w=x.pivot(index='question',columns='platform',values=metric)[p];assert not w.isna().any().any();v=w.to_numpy();binary=metric!='final_accurate_fraction';res=cochrans_q(v) if binary else st.friedmanchisquare(*v.T);G.append(dict(outcome=metric,test='Cochran Q' if binary else 'Friedman',statistic=res.statistic,p=res.pvalue,n_questions=25,kendall_W=(res.statistic/75 if not binary else np.nan)))
 temp=[]
 for i,j in itertools.combinations(range(4),2):
  dif=v[:,i]-v[:,j];lo,hi=pct(dif[qi].mean(1));n10=int((dif>0).sum());n01=int((dif<0).sum());pv=binomtest(n10,n10+n01).pvalue if binary and n10+n01 else (1. if np.allclose(dif,0) else wilcoxon(dif,zero_method='wilcox',alternative='two-sided').pvalue)
  temp.append(dict(outcome=metric,platform_A=p[i],platform_B=p[j],mean_difference=dif.mean(),lo=lo,hi=hi,p=pv,n_A_greater=n10,n_B_greater=n01))
 for row,pv in zip(temp,multipletests([q['p'] for q in temp],method='holm')[1]):row['p_holm']=pv
 pairs+=temp
for row,pv in zip(G,multipletests([q['p'] for q in G],method='holm')[1]):row['p_holm_all_outcomes']=pv
save(G,'paired_global');save(pairs,'paired_comparisons')
# Quality/readability associations at response level. Spearman with question-block bootstrap; p values from rank regression with cluster-robust SE (not conventional iid Spearman p).
from scipy.stats import rankdata
corr=[];fitrows=[]
predictors=['mDISCERN','GQS','source_sum','remaining_sum','words','FRES','FKGL','GFI','CLI','lexical_density']
for scope,z in [('All',x)]+[(k,x[x.platform==k]) for k in p]:
 z=z.sort_values(keys).reset_index(drop=True);n=len(z);bs=order[qi].reshape(B,100) if n==100 else qi
 for v in predictors:
  y=z.final_accurate_fraction.to_numpy();u=z[v].to_numpy();rho=st.spearmanr(u,y).statistic
  # rerank every bootstrap sample (ties retained)
  u1=rankdata(u[bs],axis=1);y1=rankdata(y[bs],axis=1);u1-=u1.mean(1,keepdims=True);y1-=y1.mean(1,keepdims=True);br=np.divide((u1*y1).sum(1),np.sqrt((u1*u1).sum(1)*(y1*y1).sum(1)),out=np.full(B,np.nan),where=np.sqrt((u1*u1).sum(1)*(y1*y1).sum(1))>0);lo,hi=pct(br)
  zz=z.assign(rx=rankdata(u),ry=rankdata(y));fit=smf.ols('ry ~ rx',zz).fit(cov_type='cluster',cov_kwds={'groups':zz.question},use_t=True);corr.append(dict(scope=scope,predictor=v,outcome='final_accurate_fraction',n=n,rho=rho,lo=lo,hi=hi,p_cluster_rank_regression=fit.pvalues['rx']))
for scope in ['All']+p:
 rows=[q for q in corr if q['scope']==scope]
 for q,pv in zip(rows,multipletests([q['p_cluster_rank_regression'] for q in rows],method='holm')[1]):q['p_holm']=pv
save(corr,'accuracy_correlations')
# Separate models to avoid collinearity: accuracy fraction OLS, platform and question fixed effects, length-adjusted (except length itself); cluster at question.
for v in predictors:
 z=x.copy();z['predictor_z']=(z[v]-z[v].mean())/z[v].std(ddof=0);z['length100']=z.words/100;formula='final_accurate_fraction ~ predictor_z + C(platform) + C(question)'+(' + length100' if v!='words' else '')
 fit=smf.ols(formula,z).fit(cov_type='cluster',cov_kwds={'groups':z.question},use_t=True);lo,hi=fit.conf_int().loc['predictor_z'];fitrows.append(dict(predictor=v,model=formula,n=int(fit.nobs),clusters=25,beta=fit.params.predictor_z,lo=lo,hi=hi,p=fit.pvalues.predictor_z,r2=fit.rsquared,predictions_below0=int((fit.fittedvalues<0).sum()),predictions_above1=int((fit.fittedvalues>1).sum()),rank=fit.model.rank,df_resid=fit.df_resid))
for row,pv in zip(fitrows,multipletests([q['p'] for q in fitrows],method='holm')[1]):row['p_holm']=pv
save(fitrows,'adjusted_associations')
# Sensitivity: each expert independently and strict binary harm/false; leave no-factual units out, no re-adjudication.
sens=[]
for pre in ['E1','E2','final']:
 for name in ['accurate_fraction','any_false','any_unverifiable','any_harm']:
  v=x.pivot(index='question',columns='platform',values=f'{pre}_{name}')[p].dropna().to_numpy(); rr=st.friedmanchisquare(*v.T) if name=='accurate_fraction' else cochrans_q(v);sens.append(dict(assessment=pre,outcome=name,n_questions=len(v),statistic=rr.statistic,p=rr.pvalue))
save(sens,'expert_sensitivity');save(a[a.question.isin([15,16,22]) & (a.platform=='Grok')][['claim_id','question','original_unit','final_accuracy','final_false','final_unverifiable','final_harm','consensus_reason']],'target_claims_as_adjudicated');save(c[c.question.isin([15,16,22]) & (c.platform=='Grok')],'target_attributions_as_adjudicated')
(out/'environment.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,statsmodels=statsmodels.__version__,sklearn=sklearn.__version__,seed=42,bootstrap=B),indent=2));print('OK',len(checks),'hashes',len(x),'responses',len(a),'units',len(c),'attribution rows')
