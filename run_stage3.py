from pathlib import Path
import re, hashlib, zipfile, json, sys, platform, itertools, warnings
from collections import Counter
from functools import lru_cache
import numpy as np, pandas as pd, scipy, cmudict, textblob.en, importlib.metadata as md
from scipy.stats import friedmanchisquare, wilcoxon, spearmanr
from statsmodels.stats.multitest import multipletests
from docx import Document
BASE=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/mnt/data')
OUT=Path(sys.argv[2]) if len(sys.argv)>2 else BASE/'PLOS_Stage3'; OUT.mkdir(exist_ok=True)
P=['ChatGPT','DeepSeek','Gemini','Grok']; rng=np.random.default_rng(42)
sha=lambda b:hashlib.sha256(b).hexdigest()
inputs={}
def getzip(name):
 p=BASE/name; inputs[name]=sha(p.read_bytes()); z=zipfile.ZipFile(p); m=pd.read_csv(z.open('output_manifest_sha256.csv')); assert all(sha(z.read(row.file))==row.sha256 and len(z.read(row.file))==row.bytes for row in m.itertuples());return z,len(m)
z1,n1=getzip('PLOS_ONE_Stage1_Data_Lock_r01.zip');z2,n2=getzip('PLOS_ONE_Stage2_Quality_Reanalysis_r01.zip')
r=pd.read_csv(z1.open('responses_100.csv')); w2=pd.read_csv(z2.open('word_counts_stage2.csv')); q=pd.read_csv(z2.open('response_means_696.csv'))
assert len(r)==100 and not r.duplicated(['question','platform']).any() and set(r.platform)==set(P) and all(sha(t.encode())==h for t,h in zip(r.response_text,r.sha256))
# Frozen word definition inherited from Stage 2; original texts not rewritten.
word_re=re.compile(r"[^\W_]+(?:[’'\-][^\W_]+)*")
d=cmudict.dict()
# Pronunciation overrides for vaccine-related out-of-dictionary terms, specified independently of model identity.
manual={'unvaccinated':5,'mrna':4,'thiomersal':4,'thimerosal':4,'hib':1,'pneumococcal':4,'covid':2,'adjuvants':3,'hpv':3,'ethylmercury':5,'chickenpox':3,'mmr':3,'vaers':1,'myocarditis':5,'sspe':4,'eudravigilance':6,'immunocompromised':6,'dtap':2,'dbt':3,'rotavirus':4,'neomycin':4,'asd':3,'methylmercury':5,'aap':3,'aefi':4,'kiggs':1,'ipv':3,'gbs':3,'guillain':2,'barré':2,'thrombocytopenia':6,'astrazeneca':5,'h1n1':4,'dpt':3,'gmp':3,'polysorbate':4,'vigibase':4,'datalink':3,'neurodevelopmental':7,'contraindication':6,'vaccinating':4,'soreness':2,'paediatric':4,'paediatrician':5,'immunisation':5,'rinderpest':3,'pericarditis':5,'autoimmunity':6,'gaziantep':4}
digits=[2,1,1,1,1,1,1,2,1,1]
@lru_cache(None)
def syll(w):
 k=w.lower().replace('’',"'")
 if k in d:return sum(x[-1:].isdigit() for x in d[k][0]),'CMU_first'
 if k in manual:return manual[k],'override'
 if '-' in k:
  a=[syll(x) for x in k.split('-') if x];return sum(x[0] for x in a),'compound'
 if k.isdigit():return sum(digits[int(x)] for x in k),'digit_by_digit'
 if k.endswith("'s"):return syll(k[:-2])[0],'possessive'
 if w.isupper() and w.isalpha() and len(w)<=8:return sum(3 if x=='W' else 1 for x in w),'initialism'
 # deterministic vowel-group heuristic, with final silent e and consonant-le rules
 a=re.sub('[^a-z]','',k); n=len(re.findall('[aeiouy]+',a))
 if a.endswith('e') and not re.search(r'[^aeiouy]le$',a) and n>1:n-=1
 return max(1,n),'vowel_heuristic'
# protect periods inside decimals and common abbreviations, do not count semicolons in strict mode.
def sentences(t,semi=False):
 s=re.sub(r'(?<=\d)\.(?=\d)', '∯',t)
 s=re.sub(r'\bNo\.(?=\s*\d)',lambda m:m[0].replace('.','∯'),s,flags=re.I)
 s=re.sub(r'\b(?:e\.g\.|i\.e\.|U\.S\.|U\.K\.|et al\.|Dr\.|Mr\.|Mrs\.|Fig\.)',lambda m:m[0].replace('.','∯'),s,flags=re.I)
 # Require word-bearing segment before delimiter; trailing fragment is separately counted, not a sentence.
 parts=re.split(r'([.!?;]+)' if semi else r'([.!?]+)',s)
 n=sum(bool(word_re.search(parts[i])) for i in range(0,len(parts)-1,2)); trailing=len(word_re.findall(parts[-1]))
 return n,trailing
assert sentences('No. Vaccines work.')==(2,0)
assert sentences('The value is 3.5; vaccination helps.')==(1,0)
assert sentences('The value is 3.5; vaccination helps.',True)==(2,0)
# lexical density: tag frozen tokens in order, exclude auxiliaries / modals, count N/V/J/R.
aux={'be','am','is','are','was','were','been','being','have','has','had','having','do','does','did','done','doing'}
lex_rows=[]; syll_rows=Counter(); data=[]
for x in r.itertuples():
 t=x.response_text; ws=word_re.findall(t); W=len(ws)
 tagged=textblob.en.tag(' '.join(ws),tokenize=False); assert [a for a,b in tagged]==ws,(x.response_id,tagged[:10],ws[:10])
 vals=[syll(w) for w in ws]; S=sum(v[0] for v in vals); poly=sum(v[0]>=3 for v in vals); letters=sum(c.isalpha() for c in t); chars=len(t); nonspace=sum(not c.isspace() for c in t)
 # GFI operational approximation: exclude POS proper nouns, hyphenated compounds and suffix-only polysyllables
 complex_n=0; excludes=Counter(); content=0
 for (w,tag),(v,method) in zip(tagged,vals):
  syll_rows[(w,v,method)]+=1
  if tag.startswith(('NN','VB','JJ','RB')) and not (tag.startswith('VB') and w.lower() in aux):content+=1
  if v>=3:
   if tag in ('NNP','NNPS'):excludes['proper']+=1;continue
   if '-' in w:excludes['hyphen']+=1;continue
   stems=[]
   for suffix in ('ing','ed','es'):
    if w.lower().endswith(suffix) and len(w)>len(suffix)+2:
     stem=w.lower()[:-len(suffix)];stems += [stem,stem+'e']
     if len(stem)>2 and stem[-1]==stem[-2]:stems.append(stem[:-1])
   if any(k in d and syll(k)[0]<3 for k in stems):excludes['suffix']+=1;continue
   complex_n+=1
 for mode in ('strict','semicolon'):
  N,trail=sentences(t,mode=='semicolon');assert N>0
  data.append(dict(response_id=x.response_id,question=x.question,platform=x.platform,mode=mode,words=W,sentences=N,trailing_fragment_words=trail,characters_including_whitespace=chars,characters_excluding_whitespace=nonspace,letters=letters,syllables=S,polysyllables=poly,complex_words=complex_n,fog_excluded_proper=excludes['proper'],fog_excluded_hyphen=excludes['hyphen'],fog_excluded_suffix=excludes['suffix'],semicolons=t.count(';'),content_words=content,lexical_density=100*content/W,FRES=206.835-1.015*W/N-84.6*S/W,FKGL=.39*W/N+11.8*S/W-15.59,SMOG_exploratory=1.043*np.sqrt(poly*30/N)+3.1291,SMOG_valid_30=N>=30,GFI=.4*(W/N+100*complex_n/W),GFI_all_polysyllables=.4*(W/N+100*poly/W),CLI=.0588*100*letters/W-.296*100*N/W-15.8,sha256=x.sha256))
a=pd.DataFrame(data); a.to_csv(OUT/'readability_both_rules.csv',index=False); strict=a[a['mode']=='strict'].copy();semi=a[a['mode']=='semicolon'].copy()
pd.DataFrame([(w,v,m,n) for (w,v,m),n in syll_rows.items()],columns=['token','syllables','method','frequency']).sort_values(['method','frequency'],ascending=[True,False]).to_csv(OUT/'syllable_lexicon_audit.csv',index=False)
check=strict[['response_id','question','platform','words']].merge(w2,on=['response_id','question','platform'],suffixes=('_stage3','_stage2'),validate='1:1');check['difference']=check.words_stage3-check.words_stage2;assert len(check)==100 and check.difference.eq(0).all();check.to_csv(OUT/'stage2_word_count_reconciliation.csv',index=False)
# original Table L with 100 rows
p=BASE/'S1_Text.docx';inputs[p.name]=sha(p.read_bytes()); doc=Document(p); t=doc.tables[11]; rows=[[c.text for c in row.cells] for row in t.rows];old=pd.DataFrame(rows[1:],columns=['question','platform','old_mDISCERN','old_GQS','old_words','old_FRES','old_FKGL','old_SMOG','old_GFI','old_CLI','old_lexical_density']);old.question=old.question.astype(int);print('old platforms',old.platform.unique());
for c in old.columns[2:]:old[c]=pd.to_numeric(old[c],errors='raise')
assert len(old)==100 and not old.duplicated(['question','platform']).any()
raw=pd.DataFrame([[c.text for c in row.cells] for row in doc.tables[1].rows][1:],columns=['question','platform','text']);raw.question=raw.question.astype(int);audit=r.merge(raw,on=['question','platform'],validate='1:1');assert len(audit)==100 and all(re.sub(r'\s+',' ',x).strip()==re.sub(r'\s+',' ',y).strip() for x,y in zip(audit.response_text,audit.text))
merged=strict.merge(old,on=['question','platform'],validate='1:1').merge(q[['question','platform','mDISCERN','GQS']],on=['question','platform'],validate='1:1');assert len(merged)==100
for c,new in [('words','words'),('FRES','FRES'),('FKGL','FKGL'),('SMOG','SMOG_exploratory'),('GFI','GFI'),('CLI','CLI'),('lexical_density','lexical_density')]:merged['delta_'+c]=merged[new]-merged['old_'+c]
merged.to_csv(OUT/'original_Table_L_comparison.csv',index=False)
cols=['question','platform','response_id','mDISCERN','GQS','words','sentences','trailing_fragment_words','characters_including_whitespace','characters_excluding_whitespace','letters','syllables','polysyllables','complex_words','semicolons','FRES','FKGL','SMOG_exploratory','SMOG_valid_30','GFI','CLI','lexical_density']
merged[cols].sort_values(['question','platform']).to_csv(OUT/'Table_L_revised.csv',index=False)
# Audit all Q14/Q15 pairs and Q16 ChatGPT; report exact old identical metrics vs new.
flags=[]
for p in P:
 b=merged[(merged.platform==p)&merged.question.isin([14,15])].set_index('question');
 for m in ['words','FRES','FKGL','SMOG','GFI','CLI']:
  c='SMOG_exploratory' if m=='SMOG' else m;flags.append(dict(platform=p,metric=m,old_Q14=b.loc[14,'old_'+m],old_Q15=b.loc[15,'old_'+m],old_identical=b.loc[14,'old_'+m]==b.loc[15,'old_'+m],new_Q14=b.loc[14,c],new_Q15=b.loc[15,c],new_identical=b.loc[14,c]==b.loc[15,c],different_text_hash=b.loc[14,'sha256']!=b.loc[15,'sha256']))
pd.DataFrame(flags).to_csv(OUT/'Q14_Q15_duplicate_audit.csv',index=False);merged[(merged.platform=='ChatGPT')&(merged.question==16)][['question','platform','old_words','words']].to_csv(OUT/'ChatGPT_Q16_audit.csv',index=False)
metrics=['words','sentences','characters_including_whitespace','characters_excluding_whitespace','letters','FRES','FKGL','GFI','CLI','lexical_density','SMOG_exploratory','GFI_all_polysyllables']
desc=[];globals=[];pairs=[]
for mode,frame in a.groupby('mode'):
 for metric in metrics:
  pivot=frame.pivot(index='question',columns='platform',values=metric)[P]; assert pivot.shape==(25,4) and not pivot.isna().any().any(); boot=rng.integers(0,25,(10000,25)); mat=pivot.values
  for j,p in enumerate(P):
   v=mat[:,j];lo,hi=np.percentile(v[boot].mean(axis=1),[2.5,97.5]);desc.append(dict(mode=mode,metric=metric,platform=p,n=25,mean=v.mean(),sd=v.std(ddof=1),median=np.median(v),q1=np.quantile(v,.25),q3=np.quantile(v,.75),min=v.min(),max=v.max(),ci_low=lo,ci_high=hi))
  # SMOG is exploratory only; no validated inference. Still show clearly labelled exploratory comparison for reviewer.
  stat,pv=friedmanchisquare(*mat.T);globals.append(dict(mode=mode,metric=metric,n=25,chi2=stat,df=3,p=pv,kendall_W=stat/75,exploratory=metric in ('SMOG_exploratory','GFI_all_polysyllables')))
  pp=[]
  for i,j in itertools.combinations(range(4),2):
   diff=mat[:,i]-mat[:,j];res=wilcoxon(diff,zero_method='wilcox',alternative='two-sided') if np.any(diff) else (0,1);lo,hi=np.percentile(diff[boot].mean(axis=1),[2.5,97.5]);pp.append(dict(mode=mode,metric=metric,platform_A=P[i],platform_B=P[j],mean_difference=diff.mean(),median_difference=np.median(diff),ci_low=lo,ci_high=hi,p=res[1],exploratory=metric in ('SMOG_exploratory','GFI_all_polysyllables')))
  for row,adj in zip(pp,multipletests([x['p'] for x in pp],method='holm')[1]):row['p_holm']=adj
  pairs.extend(pp)
pd.DataFrame(desc).to_csv(OUT/'descriptive.csv',index=False);pd.DataFrame(globals).to_csv(OUT/'friedman.csv',index=False);pd.DataFrame(pairs).to_csv(OUT/'pairwise_holm.csv',index=False)
# Thresholds for grade-level benchmark, no direct comprehension data.
thresholds=[]
for p,b in strict.groupby('platform'):
 for m in ['FKGL','GFI','CLI']:
  for cut in [6,8]:thresholds.append(dict(platform=p,metric=m,threshold=cut,n=len(b),at_or_below=int((b[m]<=cut).sum()),above=int((b[m]>cut).sum())))
pd.DataFrame(thresholds).to_csv(OUT/'grade_thresholds.csv',index=False)
# Rebuild original response-level correlation matrix with revised quality means; BH across 55 correlations (or actual size).
vars=['mDISCERN','GQS','words','sentences','characters_including_whitespace','FRES','FKGL','SMOG_exploratory','GFI','CLI','lexical_density'];corr=[]
for x,y in itertools.combinations(vars,2):
 rho,pv=spearmanr(merged[x],merged[y]);corr.append(dict(variable_1=x,variable_2=y,n=100,rho=rho,p=pv,exploratory='SMOG_exploratory' in (x,y)))
for row,adj in zip(corr,multipletests([x['p'] for x in corr],method='fdr_bh')[1]):row['p_bh']=adj
pd.DataFrame(corr).to_csv(OUT/'Table_I_revised_correlations.csv',index=False)
# Explicit reconciliation of length correlations to stage 2 (rho from same tokens)
oldc=pd.read_csv(z2.open('length_correlations.csv')); cc=[]
for outcome in ['mDISCERN','GQS']:
 for p in ['All']+P:
  b=merged if p=='All' else merged[merged.platform==p];rho,pv=spearmanr(b[outcome],b.words); prior=oldc[(oldc.dataset==696)&(oldc.outcome==outcome)&(oldc.platform==p)].iloc[0].rho;cc.append(dict(outcome=outcome,platform=p,rho_stage2=prior,rho_stage3=rho,delta=rho-prior));assert abs(rho-prior)<1e-10
pd.DataFrame(cc).to_csv(OUT/'stage2_length_correlation_reconciliation.csv',index=False)
# Trailing unpunctuated fragment sensitivity: count each as one additional sentence.
f=strict.copy(); f['sentences']=f.sentences+(f.trailing_fragment_words>0).astype(int);W=f.words;N=f.sentences;S=f.syllables
f['FRES']=206.835-1.015*W/N-84.6*S/W;f['FKGL']=.39*W/N+11.8*S/W-15.59;f['GFI']=.4*(W/N+100*f.complex_words/W);f['CLI']=.0588*100*f.letters/W-.296*100*N/W-15.8
tr=[]
for metric in ['FRES','FKGL','GFI','CLI']:
 mat=f.pivot(index='question',columns='platform',values=metric)[P];pvals=[];temp=[]
 for i,j in itertools.combinations(P,2):
  diff=mat[i]-mat[j];pval=wilcoxon(diff).pvalue;pvals.append(pval);temp.append(dict(metric=metric,platform_A=i,platform_B=j,mean_A=mat[i].mean(),mean_B=mat[j].mean(),mean_difference=diff.mean(),p=pval))
 for row,pval in zip(temp,multipletests(pvals,method='holm')[1]):row['p_holm']=pval
 tr+=temp
pd.DataFrame(tr).to_csv(OUT/'trailing_fragment_sensitivity.csv',index=False)
# Explicit validity checks and environment
assert len(a)==200 and a.SMOG_valid_30.sum()==0 and (a['sentences']>0).all() and a.lexical_density.between(0,100).all()
assert (strict.set_index('response_id').words==semi.set_index('response_id').words).all()
assert np.allclose(strict.FRES,206.835-1.015*strict.words/strict.sentences-84.6*strict.syllables/strict.words)
assert (strict.semicolons.groupby(strict.platform).sum().to_dict()=={'ChatGPT':8,'DeepSeek':13,'Gemini':6,'Grok':64})
env=dict(python=sys.version,packages={k:md.version(k) for k in ['numpy','pandas','scipy','statsmodels','cmudict','textblob','python-docx']},seed=42,inputs_sha256=inputs,stage1_manifest_files=n1,stage2_manifest_files=n2)
(OUT/'environment.json').write_text(json.dumps(env,indent=2)); print('ENV',env['packages']); print('sentences',strict.sentences.describe().to_dict());print('Q16',merged[(merged.question==16)&(merged.platform=='ChatGPT')][['old_words','words']].to_dict('records'));print('syll method tokens',pd.DataFrame([(w,v,m,n) for (w,v,m),n in syll_rows.items()],columns=['token','syllables','method','frequency']).groupby('method').frequency.sum().to_dict());print('DESC',pd.DataFrame(desc).query("metric in ['FRES','FKGL','SMOG_exploratory','GFI','CLI','lexical_density','words','sentences']").pivot(index=['mode','metric'],columns='platform',values='mean').round(2));print('Gemini Grok',pd.DataFrame(pairs).query("platform_A=='Gemini' and platform_B=='Grok' and metric in ['FRES','FKGL','GFI','SMOG_exploratory','CLI']")[['mode','metric','mean_difference','p_holm']].to_string(index=False));print('Threshold',pd.DataFrame(thresholds).query("metric=='FKGL'").to_string(index=False))
