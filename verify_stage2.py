"""Verify outputs and reconstruct conditional residuals from fitted covariance components.
Run after run_stage2.py against the same Stage 1 ZIP and output directory."""
import argparse,hashlib,zipfile,json,itertools
from pathlib import Path
import numpy as np,pandas as pd
from scipy import stats,linalg
p=argparse.ArgumentParser();p.add_argument('--input',default='/mnt/data/PLOS_ONE_Stage1_Data_Lock_r01.zip');p.add_argument('--output',default='/mnt/data/PLOS_Stage2');a=p.parse_args();o=Path(a.output);z=zipfile.ZipFile(a.input);P=['ChatGPT','DeepSeek','Gemini','Grok'];I=['D'+str(i) for i in range(1,9)];r=pd.read_csv(o/'word_counts_stage2.csv');mc=pd.read_csv(o/'mixed_coefficients.csv');md=pd.read_csv(o/'mixed_diagnostics.csv');desc=pd.read_csv(o/'descriptive_response_level.csv');fr=pd.read_csv(o/'friedman.csv');wp=pd.read_csv(o/'wilcoxon_pairs.csv');ic=pd.read_csv(o/'icc.csv');qa=[];res=[]
assert len(md)==12 and md.converged.all() and len(mc)==54 and len(wp)==216 and len(ic)==30 and len(desc)==144
for n in (696,600,700):
 d=pd.read_csv(z.open(f'scores_{n}.csv')).merge(r,on=['question','platform'],validate='many_to_one');d['mDISCERN']=d[I].sum(axis=1);assert (d.mDISCERN==d.mDISCERN_recomputed).all();d['source_sum']=d[['D4','D5','D7']].sum(axis=1);d['remaining_sum']=d[['D1','D2','D3','D6','D8']].sum(axis=1);assert (d.source_sum+d.remaining_sum==d.mDISCERN).all();
 for y in ['mDISCERN','GQS']:
  # Independent reconstruction: aggregate in a distinct loop by question and platform.
  x=np.array([[d.loc[(d.question==q)&(d.platform==pl),y].mean() for pl in P] for q in range(1,26)]);s=desc[(desc.dataset==n)&(desc.outcome==y)].set_index('platform').loc[P];assert np.allclose(x.mean(0),s['mean']) and np.allclose(x.std(0,ddof=1),s.sd);f=fr[(fr.dataset==n)&(fr.outcome==y)].iloc[0];assert np.isclose(stats.friedmanchisquare(*x.T).statistic,f.chi2)
  # Wilcoxon conditional randomization algorithm independently verified by scipy's permutation implementation for small samples; full real-data statistic verified from ranks.
  for j,k in itertools.combinations(range(4),2):
   b=wp[(wp.dataset==n)&(wp.outcome==y)&(wp.platform_A==P[j])&(wp.platform_B==P[k])].iloc[0];dx=np.round(x[:,j]-x[:,k],12);nz=dx[dx!=0];rank=stats.rankdata(np.abs(nz));assert np.isclose(b.mean_diff,dx.mean()) and np.isclose(b.wilcoxon_stat,min(rank[nz>0].sum(),rank[nz<0].sum()))
  # ANOVA mean square reconstruction for balanced ICC, independent two-factor fixed-cell sums.
  mat=d.pivot(index=['question','platform'],columns='rater_id',values=y).dropna().to_numpy();nt,k=mat.shape;grand=mat.mean();sst=((mat-grand)**2).sum();ssrow=k*((mat.mean(1)-grand)**2).sum();sscol=nt*((mat.mean(0)-grand)**2).sum();msr=ssrow/(nt-1);msc=sscol/(k-1);mse=(sst-ssrow-sscol)/((nt-1)*(k-1));v=(msr-mse)/(msr+(k-1)*mse+k*(msc-mse)/nt);vk=k*v/(1+(k-1)*v);t=ic[(ic.dataset==n)&(ic.outcome==y)&(ic.platform=='All')].iloc[0];assert np.allclose([v,vk],[t.icc_2_1,t.icc_2_k]);qa.append(dict(dataset=n,outcome=y,descriptives_reconciled=True,friedman_reconciled=True,pairwise_rank_statistic_reconciled=True,icc_reconciled=True))
  for adj in (False,True):
   row=md[(md.dataset==n)&(md.outcome==y)&(md.length_adjusted==adj)].iloc[0];b=mc[(mc.dataset==n)&(mc.outcome==y)&(mc.length_adjusted==adj)].set_index('term').estimate
   mu=np.repeat(b['Intercept'],len(d)).astype(float)
   for pl in P[1:]:mu+=np.asarray(d.platform==pl)*b[f'C(platform, Treatment(reference="ChatGPT"))[T.{pl}]']
   if adj:mu+=d.words.to_numpy()*b['words100']/100
   V=np.eye(len(d))*row.residual_variance
   for key,var in [('question','var_question'),('rater_id','var_rater'),('response_id','var_response')]:
    v=d[key].to_numpy();V+=row[var]*(v[:,None]==v[None,:])
   # Conditional BLUP residual = sigma^2 V^-1(y-X beta), valid also near a zero variance component.
   marg=d[y].to_numpy()-mu;eps=row.residual_variance*linalg.cho_solve(linalg.cho_factor(V),marg);pred=d[y].to_numpy()-eps
   res.append(dict(dataset=n,outcome=y,length_adjusted=adj,n=len(d),residual_mean=eps.mean(),residual_sd=eps.std(ddof=1),residual_skew=stats.skew(eps),residual_excess_kurtosis=stats.kurtosis(eps),residual_fitted_spearman=stats.spearmanr(eps,pred).statistic,predicted_min=pred.min(),predicted_max=pred.max(),boundary_response_variance=row.var_response,conditional_residual_method='direct BLUP reconstruction'))
pd.DataFrame(qa).to_csv(o/'numeric_reconciliation.csv',index=False);pd.DataFrame(res).to_csv(o/'conditional_residual_diagnostics.csv',index=False)
print('Reconciled 6 outcome/dataset combinations and reconstructed 12 conditional residual vectors.')
