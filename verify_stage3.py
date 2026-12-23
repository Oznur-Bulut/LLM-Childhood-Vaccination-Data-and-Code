"""Independent arithmetic and lineage checks; optional question-cluster bootstrap for the descriptive correlation matrix."""
from pathlib import Path
import sys, zipfile, hashlib
import pandas as pd, numpy as np
from scipy.stats import rankdata, spearmanr, friedmanchisquare
from itertools import combinations
B=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/mnt/data')
O=Path(sys.argv[2]) if len(sys.argv)>2 else B/'PLOS_Stage3'
with zipfile.ZipFile(B/'PLOS_ONE_Stage1_Data_Lock_r01.zip') as z:r=pd.read_csv(z.open('responses_100.csv'))
with zipfile.ZipFile(B/'PLOS_ONE_Stage2_Quality_Reanalysis_r01.zip') as z:q=pd.read_csv(z.open('response_means_696.csv'));w=pd.read_csv(z.open('word_counts_stage2.csv'))
a=pd.read_csv(O/'readability_both_rules.csv');L=pd.read_csv(O/'Table_L_revised.csv');desc=pd.read_csv(O/'descriptive.csv');g=pd.read_csv(O/'friedman.csv');p=pd.read_csv(O/'pairwise_holm.csv');tests=[]
def chk(label,cond):
 tests.append({'check':label,'pass':bool(cond)});assert cond,label
chk('200 mode-response rows',len(a)==200 and not a.duplicated(['response_id','mode']).any())
chk('100 revised Table L rows',len(L)==100 and not L.duplicated(['question','platform']).any())
for mode in ['strict','semicolon']:
 t=a[a['mode']==mode].merge(r[['response_id','response_text','sha256']],on='response_id',suffixes=('','_source'),validate='1:1').merge(w[['response_id','words']],on='response_id',suffixes=('','_stage2'),validate='1:1')
 chk(mode+' source byte hashes',all(hashlib.sha256(s.encode()).hexdigest()==h for s,h in zip(t.response_text,t.sha256)) and t.sha256.eq(t.sha256_source).all())
 chk(mode+' exact word count match',t.words.eq(t.words_stage2).all())
 chk(mode+' character counts',t.characters_including_whitespace.eq(t.response_text.str.len()).all() and all(sum(not x.isspace() for x in s)==n for s,n in zip(t.response_text,t.characters_excluding_whitespace)))
 chk(mode+' letters',all(sum(x.isalpha() for x in s)==n for s,n in zip(t.response_text,t.letters)))
 W=t.words;N=t.sentences;S=t.syllables;C=t.complex_words;P=t.polysyllables;A=t.letters
 for metric,v in {'FRES':206.835-1.015*W/N-84.6*S/W,'FKGL':.39*W/N+11.8*S/W-15.59,'GFI':.4*W/N+40*C/W,'CLI':(5.88*A-29.6*N)/W-15.8,'SMOG_exploratory':3.1291+1.043*np.sqrt(30*P/N),'lexical_density':100*t.content_words/W}.items():
  chk(mode+' '+metric+' arithmetic all rows',np.allclose(t[metric],v,rtol=1e-11,atol=1e-11))
 for k,b in desc[desc['mode']==mode].groupby('metric'):
  for x in b.itertuples():
   v=t[t.platform==x.platform][k];chk(mode+' '+k+' '+x.platform+' summary',len(v)==x.n==25 and np.isclose(v.mean(),x.mean) and np.isclose(v.std(ddof=1),x.sd))
  mat=t.pivot(index='question',columns='platform',values=k);res=friedmanchisquare(*mat.to_numpy().T);z=g[(g['mode']==mode)&(g.metric==k)].iloc[0];chk(mode+' '+k+' Friedman',np.isclose(res.statistic,z.chi2) and np.isclose(res.pvalue,z.p))
 for metric,b in p[p['mode']==mode].groupby('metric'):
  order=b.sort_values('p');raw=order.p.to_numpy();adj=np.minimum(1,np.maximum.accumulate(raw*np.arange(len(raw),0,-1)));chk(mode+' '+metric+' Holm',np.allclose(adj,order.p_holm))
chk('all SMOG values exploratory',not a.SMOG_valid_30.any() and a.sentences.max()<30)
chk('Q14-Q15 no duplicate six metrics after reanalysis',not pd.read_csv(O/'Q14_Q15_duplicate_audit.csv').new_identical.any())
chk('stage 2 correlations unchanged',pd.read_csv(O/'stage2_length_correlation_reconciliation.csv').delta.abs().max()<1e-12)
# Block bootstrap: sample question IDs with replacement, retain all four platform responses per draw. Re-rank for each resample.
vars=['mDISCERN','GQS','words','sentences','characters_including_whitespace','FRES','FKGL','SMOG_exploratory','GFI','CLI','lexical_density']
P=['ChatGPT','DeepSeek','Gemini','Grok']; L=L.assign(platform=pd.Categorical(L.platform,P)).sort_values(['question','platform']);X=L[vars].to_numpy().reshape(25,4,len(vars));rng=np.random.default_rng(42);arr=[]
for _ in range(20):
 idx=rng.integers(0,25,(500,25));v=X[idx].reshape(500,100,len(vars));v=rankdata(v,axis=1);v-=v.mean(axis=1,keepdims=True);den=np.sqrt(np.sum(v*v,axis=1,keepdims=True));v=np.divide(v,den,out=np.zeros_like(v),where=den!=0);arr.append(np.einsum('bni,bnj->bij',v,v))
arr=np.concatenate(arr);c=[]
for i,j in combinations(range(len(vars)),2):
 rho,_=spearmanr(L[vars[i]],L[vars[j]]);lo,hi=np.percentile(arr[:,i,j],[2.5,97.5]);c.append({'variable_1':vars[i],'variable_2':vars[j],'rho':rho,'cluster_ci_low':lo,'cluster_ci_high':hi,'n_questions':25,'n_responses':100,'bootstrap_draws':10000,'exploratory':True})
pd.DataFrame(c).to_csv(O/'correlation_question_bootstrap.csv',index=False)
pd.DataFrame(tests).to_csv(O/'numeric_reconciliation.csv',index=False)
print('Passed',len(tests),'arithmetic/lineage checks; 55 question-block bootstrap correlation intervals')
