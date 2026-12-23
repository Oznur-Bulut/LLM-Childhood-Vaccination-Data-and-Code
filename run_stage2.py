import argparse,hashlib,itertools,json,re,warnings,zipfile
from pathlib import Path
import numpy as np,pandas as pd,scipy,statsmodels
from scipy import stats
from statsmodels.formula.api import mixedlm,ols
from statsmodels.stats.multitest import multipletests
p=argparse.ArgumentParser();p.add_argument('--input',default='/mnt/data/PLOS_ONE_Stage1_Data_Lock_r01.zip');p.add_argument('--output',default='/mnt/data/PLOS_Stage2');a=p.parse_args();o=Path(a.output);o.mkdir(parents=True,exist_ok=True)
z=zipfile.ZipFile(a.input);man=pd.read_csv(z.open('output_manifest_sha256.csv'));assert all(hashlib.sha256(z.read(x.file)).hexdigest()==x.sha256 and len(z.read(x.file))==x.bytes for x in man.itertuples())
P=['ChatGPT','DeepSeek','Gemini','Grok'];I=['D'+str(i) for i in range(1,9)];Y=['mDISCERN','GQS']+I+['source_sum','remaining_sum'];B=10000;rng=np.random.default_rng(20261222);ix=rng.integers(0,25,(B,25))
r=pd.read_csv(z.open('responses_100.csv'));assert len(r)==100 and not r.duplicated(['question','platform']).any();assert all(hashlib.sha256(t.encode()).hexdigest()==h for t,h in zip(r.response_text,r.sha256));r['words']=r.response_text.map(lambda s:len(re.findall(r"[^\W_]+(?:[’'\-][^\W_]+)*",s)));r['words100']=r.words/100;r[['question','platform','response_id','words']].to_csv(o/'word_counts_stage2.csv',index=False)
def save(rows,name):pd.DataFrame(rows).to_csv(o/(name+'.csv'),index=False)
def holm(df,group,field='p',output='p_holm'):
 df[output]=np.nan
 for _,x in df.groupby(group):
  j=x.index[x[field].notna()]
  if len(j):df.loc[j,output]=multipletests(df.loc[j,field],method='holm')[1]
 return df

def wilcox(d):
 d=np.round(d,12);d=d[d!=0];n=len(d)
 if n==0:return 1.,0.,0.,0
 s=np.rint(2*stats.rankdata(abs(d))).astype(int);t=int(s.sum());obs=int(s[d>0].sum());cnt=np.zeros(t+1,dtype=np.int64);cnt[0]=1
 for j in s:cnt[j:]+=cnt[:-j].copy()
 return min(1.,2*min(cnt[:obs+1].sum(),cnt[obs:].sum())/(2**n)),(2*obs-t)/t,min(obs,t-obs)/2,n

def icc(x):
 n,k=x.shape[-2:];mu=x.mean(axis=(-2,-1),keepdims=True);mr=x.mean(-1,keepdims=True);mc=x.mean(-2,keepdims=True);msr=k*((mr-mu)**2).sum(axis=(-2,-1))/(n-1);msc=n*((mc-mu)**2).sum(axis=(-2,-1))/(k-1);mse=((x-mr-mc+mu)**2).sum(axis=(-2,-1))/((n-1)*(k-1));return np.stack([(msr-mse)/(msr+(k-1)*mse+k*(msc-mse)/n),(msr-mse)/(msr+(msc-mse)/n)],axis=-1)
D=[];RD=[];F=[];W=[];ICC=[];RT=[];COR=[];models=[];diag=[];MP=[];rob=[];data={};agg={}
for sz in [696,600,700]:
 d=pd.read_csv(z.open(f'scores_{sz}.csv'));assert len(d)==sz and not d.duplicated(['rater_id','question','platform']).any() and d[I+['GQS']].isin(range(1,6)).all().all() and (d[I].sum(axis=1)==d.mDISCERN_recomputed).all();d=d.rename(columns={'mDISCERN_recomputed':'mDISCERN'});d['source_sum']=d[['D4','D5','D7']].sum(axis=1);d['remaining_sum']=d[['D1','D2','D3','D6','D8']].sum(axis=1);d=d.merge(r[['question','platform','response_id','words','words100']],on=['question','platform'],validate='many_to_one');d['platform']=pd.Categorical(d.platform,P);data[sz]=d
 ag=d.groupby(['question','platform'],observed=True)[Y].mean().reset_index().merge(r[['question','platform','words','words100']],on=['question','platform'],validate='one_to_one');agg[sz]=ag;assert len(ag)==100;ag.to_csv(o/f'response_means_{sz}.csv',index=False)
 for y in Y:
  arr=ag.pivot(index='question',columns='platform',values=y).reindex(columns=P).to_numpy();assert arr.shape==(25,4) and np.isfinite(arr).all();fr=stats.friedmanchisquare(*arr.T);F.append(dict(dataset=sz,outcome=y,n_questions=25,chi2=fr.statistic,df=3,p=fr.pvalue,kendall_W=fr.statistic/75))
  for j,pl in enumerate(P):
   x=arr[:,j];ci=np.quantile(x[ix].mean(1),[.025,.975]);raw=d.loc[d.platform==pl,y];D.append(dict(dataset=sz,outcome=y,platform=pl,n_responses=25,n_ratings=len(raw),mean=x.mean(),sd=x.std(ddof=1),median=np.median(x),q1=np.quantile(x,.25),q3=np.quantile(x,.75),mean_ci_low=ci[0],mean_ci_high=ci[1]));RD.append(dict(dataset=sz,outcome=y,platform=pl,n=len(raw),mean=raw.mean(),sd=raw.std(),median=raw.median(),q1=raw.quantile(.25),q3=raw.quantile(.75)))
  for j,k in itertools.combinations(range(4),2):
   delta=arr[:,j]-arr[:,k];pv,rb,st,ne=wilcox(delta);ci=np.quantile(delta[ix].mean(1),[.025,.975]);W.append(dict(dataset=sz,outcome=y,platform_A=P[j],platform_B=P[k],n_questions=25,n_nonzero=ne,mean_diff=delta.mean(),ci_low=ci[0],ci_high=ci[1],median_diff=np.median(delta),wilcoxon_stat=st,p=pv,rank_biserial=rb))
 for y in ['mDISCERN','GQS']:
  for pl in ['All']+P:
   sub=d if pl=='All' else d[d.platform==pl];w=sub.pivot(index=['question','platform'],columns='rater_id',values=y).dropna();x=w.to_numpy();v=icc(x);qs=w.index.get_level_values('question');groups=np.stack([np.where(qs==i)[0] for i in qs.unique()]);rr=rng.integers(0,len(groups),(B,len(groups)));b=icc(x[groups[rr].reshape(B,-1)]);ci=np.nanquantile(b,[.025,.975],axis=0);ICC.append(dict(dataset=sz,outcome=y,platform=pl,n_responses=len(x),n_questions=len(groups),n_raters=x.shape[1],icc_2_1=v[0],icc_2_1_low=ci[0,0],icc_2_1_high=ci[1,0],icc_2_k=v[1],icc_2_k_low=ci[0,1],icc_2_k_high=ci[1,1],bootstrap_valid=np.isfinite(b).all(1).sum()))
 for rid,g in d.groupby('rater_id'):
  for pl in ['All']+P:
   h=g if pl=='All' else g[g.platform==pl];RT.append(dict(dataset=sz,rater_id=rid,platform=pl,n=len(h),mDISCERN_mean=h.mDISCERN.mean(),mDISCERN_sd=h.mDISCERN.std(),GQS_mean=h.GQS.mean(),GQS_sd=h.GQS.std(),GQS_3=int((h.GQS==3).sum()),repeated_pattern_55511511=int((h[I].to_numpy()==[5,5,5,1,1,5,1,1]).all(1).sum())))
 for y in ['mDISCERN','GQS']:
  for pl in ['All']+P:
   g=ag if pl=='All' else ag[ag.platform==pl];g=g.sort_values(['question','platform']);x=g.words.to_numpy();v=g[y].to_numpy();rho=stats.spearmanr(x,v).statistic;groups=np.stack([np.where(g.question.to_numpy()==q)[0] for q in range(1,26)]);jj=groups[ix].reshape(B,-1);X=stats.rankdata(x[jj],axis=1);Z=stats.rankdata(v[jj],axis=1);X-=X.mean(1,keepdims=True);Z-=Z.mean(1,keepdims=True);den=np.sqrt((X**2).sum(1)*(Z**2).sum(1));b=np.divide((X*Z).sum(1),den,out=np.full(B,np.nan),where=den!=0);ci=np.nanquantile(b,[.025,.975]);COR.append(dict(dataset=sz,outcome=y,platform=pl,n=len(g),rho=rho,ci_low=ci[0],ci_high=ci[1],p_nominal_within_platform=stats.spearmanr(x,v).pvalue if pl!='All' else np.nan))
 print('nonparametric',sz,flush=True)
save(D,'descriptive_response_level');save(RD,'descriptive_rating_level');f=pd.DataFrame(F);f['family']=np.where(f.outcome.isin(Y[:2]),'quality','exploratory');holm(f,['dataset','family']).to_csv(o/'friedman.csv',index=False);w=holm(pd.DataFrame(W),['dataset','outcome']);w['p_holm_all_exploratory_pairs']=np.nan
for sz in [696,600,700]:
 j=w.index[(w.dataset==sz)&w.outcome.isin(Y[2:])];w.loc[j,'p_holm_all_exploratory_pairs']=multipletests(w.loc[j,'p'],method='holm')[1]
w.to_csv(o/'wilcoxon_pairs.csv',index=False);save(ICC,'icc');save(RT,'rater_diagnostics');holm(pd.DataFrame(COR),['dataset','outcome'],'p_nominal_within_platform','p_holm_within_platform').to_csv(o/'length_correlations.csv',index=False)
for sz,d in data.items():
 for y in Y[:2]:
  for adj in [False,True]:
   form=f'{y} ~ C(platform, Treatment(reference="ChatGPT"))'+(' + words100' if adj else '')
   m=mixedlm(form,d,groups=np.ones(len(d)),re_formula='0',vc_formula={'question':'0+C(question)','rater':'0+C(rater_id)','response':'0+C(response_id)'},use_sparse=True)
   with warnings.catch_warnings(record=True) as ws:
    warnings.simplefilter('always');fit=m.fit(reml=True,method=['lbfgs','bfgs','cg'],maxiter=300,disp=False)
    initial_converged=fit.converged
    if not fit.converged:
     first=fit
     retry=m.fit(reml=True,method='powell',maxiter=500,disp=False)
     if retry.converged and np.isfinite(retry.llf) and retry.llf >= first.llf-1e-6:fit=retry
   beta=fit.fe_params;cov=fit.cov_params().loc[beta.index,beta.index];ci=fit.conf_int();warns=' | '.join(dict.fromkeys(str(w.message) for w in ws));
   for t in beta.index:models.append(dict(dataset=sz,outcome=y,length_adjusted=adj,term=t,estimate=beta[t],se=fit.bse_fe[t],ci_low=ci.loc[t,0],ci_high=ci.loc[t,1],p=fit.pvalues[t],converged=fit.converged))
   V=np.zeros((4,len(beta)));V[:,0]=1
   for j,pl in enumerate(P[1:],1):V[j,next(i for i,t in enumerate(beta.index) if t.endswith('[T.'+pl+']'))]=1
   L=V[1:]-V[0];b=L@beta.to_numpy();chi=float(b@np.linalg.solve(L@cov.to_numpy()@L.T,b));rs=np.array([]);err=''
   try:rs=np.asarray(fit.resid)
   except Exception as e:err=str(e)
   diag.append(dict(dataset=sz,outcome=y,length_adjusted=adj,n=len(d),initial_converged=initial_converged,converged=fit.converged,loglik=fit.llf,residual_variance=fit.scale,**{f'var_{k}':v for k,v in zip(m.exog_vc.names,fit.vcomp)},platform_wald_chi2=chi,platform_wald_df=3,platform_wald_p=stats.chi2.sf(chi,3),residual_skew=stats.skew(rs) if len(rs) else np.nan,residual_excess_kurtosis=stats.kurtosis(rs) if len(rs) else np.nan,residual_error=err,warnings=warns))
   for j,k in itertools.combinations(range(4),2):
    l=V[j]-V[k];est=float(l@beta);se=np.sqrt(l@cov.to_numpy()@l);MP.append(dict(dataset=sz,outcome=y,length_adjusted=adj,platform_A=P[j],platform_B=P[k],estimate=est,se=se,ci_low=est-1.95996398454*se,ci_high=est+1.95996398454*se,p=2*stats.norm.sf(abs(est/se)),converged=fit.converged))
   print('mixed',sz,y,adj,fit.converged,fit.vcomp,flush=True)
   ag=agg[sz];ft=ols(form+' + C(question)',ag).fit(cov_type='cluster',cov_kwds={'groups':ag.question},use_t=True);ci2=ft.conf_int()
   for t in ft.params.index:
    if t.startswith('C(platform') or t=='words100':rob.append(dict(dataset=sz,outcome=y,length_adjusted=adj,term=t,estimate=ft.params[t],se=ft.bse[t],ci_low=ci2.loc[t,0],ci_high=ci2.loc[t,1],p=ft.pvalues[t],n_questions=25))
   save(models,'mixed_coefficients');save(diag,'mixed_diagnostics');holm(pd.DataFrame(MP),['dataset','outcome','length_adjusted']).to_csv(o/'mixed_pairs.csv',index=False);save(rob,'question_cluster_robust_check')
(o/'environment.json').write_text(json.dumps(dict(input_sha256=hashlib.sha256(Path(a.input).read_bytes()).hexdigest(),verified_input_files=len(man),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,statsmodels=statsmodels.__version__,seed=20261222,bootstrap_B=B),indent=2))
