from pathlib import Path
import argparse, hashlib, zipfile, json, sys, shutil, platform, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib import font_manager
from PIL import Image
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from io import BytesIO

arg=argparse.ArgumentParser();arg.add_argument('input',type=Path);arg.add_argument('output',type=Path);args=arg.parse_args()
B=args.input; O=args.output; O.mkdir(exist_ok=True,parents=True)
for folder in ['figures_tiff','figures_svg','figure_previews','supplementary_tables','main_tables_csv']:(O/folder).mkdir(exist_ok=True)
P=['ChatGPT','DeepSeek','Gemini','Grok']; COLORS=['#28638B','#D09A37','#458A79','#9B5876']; MARKERS=['o','s','^','D']
sha=lambda x:hashlib.sha256(x).hexdigest()
zips={}; checks=[]
for stage in range(1,6):
 path=next(B.glob(f'PLOS_ONE_Stage{stage}_*r01.zip')); z=zipfile.ZipFile(path); zips[stage]=z
 m=next(n for n in z.namelist() if n.endswith('output_manifest_sha256.csv')); prefix=m.rsplit('/',1)[0]+'/' if '/' in m else ''
 for row in pd.read_csv(z.open(m)).itertuples():
  actual=z.read(prefix+row.file); ok=sha(actual)==row.sha256 and len(actual)==row.bytes; checks.append([stage,path.name,row.file,row.sha256,ok]); assert ok,(stage,row.file)
pd.DataFrame(checks,columns=['stage','archive','file','expected_sha256','verified']).to_csv(O/'input_hash_checks.csv',index=False)
def data(s,f):
 z=zips[s]; n=next(n for n in z.namelist() if n.split('/')[-1]==f);return pd.read_csv(z.open(n),keep_default_na=True)
q=data(2,'response_means_696.csv'); r=data(3,'Table_L_revised.csv'); a=data(4,'response_level_100.csv'); raw=data(1,'scores_all_800_audit.csv'); locked=data(1,'responses_100.csv'); ac=data(4,'accuracy_by_platform.csv'); att=data(4,'attribution_and_safety_by_platform.csv'); qc=data(2,'descriptive_response_level.csv'); rd=data(3,'descriptive.csv'); f2=data(2,'friedman.csv'); f3=data(3,'friedman.csv'); f4=data(4,'paired_global.csv')
assert len(q)==len(r)==len(a)==len(locked)==100 and len(raw)==800
for d in [q,r,a,locked]: assert d.groupby('platform').size().reindex(P).eq(25).all() and not d.duplicated(['question','platform']).any()
# Cross-stage reconciliation (one record per question/platform)
for left,right,cols in [(q,r,['mDISCERN','GQS','words']),(r,a,['mDISCERN','GQS','words','FRES','FKGL','GFI','CLI','lexical_density'])]:
 m=left.merge(right,on=['question','platform'],validate='one_to_one',suffixes=('_l','_r'))
 for c in cols: assert np.allclose(m[c+'_l'],m[c+'_r'],rtol=0,atol=1e-10),c
assert int(ac.query("assessment=='final' and platform=='All'").accurate.iloc[0])==int(a.final_A.sum())
assert int(a.final_checkable.sum())==653
assert len(data(1,'scores_696.csv'))==696 and len(data(1,'scores_600.csv'))==600 and len(data(1,'scores_700.csv'))==700
# fonts: actual font substitution recorded, not misrepresented as original Arial.
fonts={f.name for f in font_manager.fontManager.ttflist}; chosen=next((f for f in ['Arial','Times New Roman','Arimo','Liberation Sans'] if f in fonts),'DejaVu Sans')
plt.rcParams.update({'font.family':chosen,'font.size':9,'axes.labelsize':10,'axes.titlesize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':8.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'svg.fonttype':'none','figure.facecolor':'white','savefig.facecolor':'white'})
qa=[]; legends=[]; src=[]
def panel(ax,t): ax.text(0,1.035,t,transform=ax.transAxes,weight='bold',fontsize=11,va='bottom')
def style(ax):ax.grid(axis='y',alpha=.18,linewidth=.5);ax.set_axisbelow(True)
def save(fig,name,legend,sources):
 fig.canvas.draw(); renderer=fig.canvas.get_renderer(); w,h=fig.canvas.get_width_height(); tight=fig.get_tightbbox(renderer); bbox=tight.transformed(fig.dpi_scale_trans); outside=bool(bbox.x0<-.5 or bbox.y0<-.5 or bbox.x1>w+.5 or bbox.y1>h+.5)
 if outside: print('BOUNDING BOX WARNING',name,bbox.bounds,w,h)
 # preserve physical size and inspect actual decoded TIFF
 tif=O/'figures_tiff'/f'{name}.tif'; svg=O/'figures_svg'/f'{name}.svg'; png=O/'figure_previews'/f'{name}.png'
 fig.savefig(tif,dpi=300,pil_kwargs={'compression':'tiff_lzw'});fig.savefig(svg);fig.savefig(png,dpi=150)
 with Image.open(tif) as im:
  im.load(); x,y=im.size; dpi=im.info.get('dpi',(0,0)); mode=im.mode
 # Matplotlib TIFF defaults RGBA; flatten on white for PLOS
 if mode!='RGB':
  with Image.open(tif) as im:
   im=im.convert('RGBA'); flat=Image.new('RGB',im.size,'white');flat.paste(im,mask=im.getchannel('A'));flat.save(tif,compression='tiff_lzw',dpi=(300,300))
 with Image.open(tif) as im:im.load();assert im.mode=='RGB';x,y=im.size;dpi=im.info['dpi']
 assert 789<=x<=2250 and y<=2625 and 300<=dpi[0]<=600 and tif.stat().st_size<10_000_000,(name,x,y,dpi)
 assert '<image' not in svg.read_text(),name
 qa.append([name,x,y,dpi[0],round(tif.stat().st_size/1e6,3),chosen,not outside,'RGB, LZW','vector (no image elements)'])
 legends.append((name,legend));src.append((name,sources));plt.close(fig)
# Figure 1: boxes and arrows within explicit figure margins
fig,ax=plt.subplots(figsize=(7.4,6.7));fig.subplots_adjust(left=.035,right=.965,top=.98,bottom=.02);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
def box(x,y,w,h,txt,fc='#F0F4F7',fs=9.5):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.008,rounding_size=0.015',facecolor=fc,edgecolor='#416071',linewidth=.8)); t=ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,linespacing=1.3);fig.canvas.draw(); bb=t.get_window_extent(fig.canvas.get_renderer()); outer=ax.transData.transform([[x,y],[x+w,y+h]]);assert bb.x0>=outer[0,0] and bb.x1<=outer[1,0] and bb.y0>=outer[0,1] and bb.y1<=outer[1,1],txt
 return (x+w/2,y,y+h)
def arrow(x0,y0,x1,y1): ax.annotate('',xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',lw=.9,color='#416071',shrinkA=1,shrinkB=1))
box(.22,.86,.56,.105,'25 parent-oriented questions\n4 free web platforms • April–May 2026');arrow(.5,.86,.5,.805)
box(.22,.70,.56,.105,'100 archived responses\n25 questions × 4 platforms');arrow(.5,.70,.5,.66)
ax.plot([.25,.75],[.66,.66],color='#416071',lw=.9);arrow(.25,.66,.25,.62);arrow(.75,.66,.75,.62)
box(.035,.49,.43,.13,'Original quality assessment\n8 specialists • 800 ratings\n8 DISCERN items + GQS');box(.535,.49,.43,.13,'Revision-stage accuracy assessment\n2 independent specialists\n698 text units + source review')
arrow(.25,.49,.25,.44);arrow(.75,.49,.75,.44)
box(.035,.28,.43,.16,'Exclude R3 (100 duplicate ratings)\nExclude R4–Q5 (4 uncertain ratings)\nPrimary: 696 ratings, 7 specialists\nSensitivity: 600 and 700 ratings',fc='#EAF2F0',fs=9)
box(.535,.28,.43,.16,'Consensus: 171 units and 55 responses\n653 factual units; 45 nonfactual units\n218 source-review records\n117 specific attributions',fc='#EAF2F0',fs=9)
arrow(.25,.28,.25,.235);arrow(.75,.28,.75,.235);ax.plot([.25,.75],[.235,.235],color='#416071',lw=.9);arrow(.5,.235,.5,.19)
box(.15,.065,.70,.125,'Paired analyses of 100 responses\nQuality, factual accuracy, source validity and readability\n25 matched question blocks; no response excluded')
save(fig,'Fig1','Fig 1. Study design and revised analytical workflow. The primary quality analysis used 696 ratings; sensitivity analyses used 600 and 700 ratings. Accuracy and citation assessment was added during revision. Readability was recomputed from the same 100 responses.','Stage 1 scores_*.csv; Stage 4 accuracy_by_platform.csv; attribution_and_safety_by_platform.csv')
# Distribution panels: boxplot plus every individual response, jitter deterministic.
def distribution(ax,frame,col,ylim=None):
 vals=[frame.loc[frame.platform==p,col].to_numpy() for p in P]; rng=np.random.default_rng(42)
 bp=ax.boxplot(vals,positions=np.arange(4),widths=.49,patch_artist=True,showfliers=False,showmeans=False,medianprops={'color':'#21323D','linewidth':1.2},whiskerprops={'color':'#667681'},capprops={'color':'#667681'})
 for i,(v,c) in enumerate(zip(vals,COLORS)):
  bp['boxes'][i].set(facecolor=c,alpha=.19,edgecolor=c,linewidth=1)
  ax.scatter(i+rng.uniform(-.17,.17,len(v)),v,s=14,facecolor=c,edgecolor='white',linewidth=.35,alpha=.8,zorder=3)
  ax.scatter(i,np.mean(v),s=35,marker='D',facecolor='white',edgecolor='#172C37',linewidth=1,zorder=4)
 ax.set_xticks(range(4),P);ax.set_xlim(-.5,3.5);style(ax)
 if ylim:ax.set_ylim(*ylim)
fig,axs=plt.subplots(1,2,figsize=(7.4,3.65));fig.subplots_adjust(left=.105,right=.97,bottom=.20,top=.90,wspace=.34)
for ax,col,yl,ylabel,t in zip(axs,['mDISCERN','GQS'],[(8,40),(1,5)],['Eight-item DISCERN sum (8–40)','Global Quality Score (1–5)'],['A','B']):
 distribution(ax,q,col,yl);ax.set_ylabel(ylabel);panel(ax,t)
fig.legend(handles=[Line2D([0],[0],marker='o',linestyle='none',color='#647681',markersize=4,label='Individual response'),Line2D([0],[0],marker='D',linestyle='none',markeredgecolor='#172C37',markerfacecolor='white',markersize=5,label='Mean')],loc='lower center',bbox_to_anchor=(.5,.015),ncol=2,frameon=False)
save(fig,'Fig2','Fig 2. Response-level distributions of perceived information quality. (A) Eight-item DISCERN sum; (B) GQS. Each dot is one response mean (25 per platform, based on six or seven raters). Boxes show the interquartile range, central lines the median, whiskers the most extreme observations within 1.5 IQR, and open diamonds the mean. Horizontal jitter is for visibility; all points, including observations outside whiskers, are shown.','Stage 2 response_means_696.csv')
# Scatter panels: no fitted trend or pooled inference
handles=[Line2D([0],[0],marker=m,linestyle='none',color=c,markeredgecolor='white',markersize=6,label=p) for p,c,m in zip(P,COLORS,MARKERS)]
def scatter_pair(name,xcols,ycols,xlabels,ylabels,ylims,caption,sources):
 fig,axs=plt.subplots(1,2,figsize=(7.4,3.7));fig.subplots_adjust(left=.11,right=.97,bottom=.23,top=.91,wspace=.35)
 for j,ax in enumerate(axs):
  for p,c,m in zip(P,COLORS,MARKERS):
   sub=a[a.platform==p];ax.scatter(sub[xcols[j]],sub[ycols[j]],s=22,marker=m,facecolor=c,edgecolor='white',linewidth=.4,alpha=.8)
  ax.set_xlabel(xlabels[j]);ax.set_ylabel(ylabels[j]);ax.set_ylim(*ylims[j]);style(ax);panel(ax,'AB'[j])
 fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.015),ncol=4,frameon=False)
 save(fig,name,caption,sources)
scatter_pair('Fig3',['words','words'],['mDISCERN','GQS'],['Word count','Word count'],['Eight-item DISCERN sum','Global Quality Score'],[(8,40),(1,5)],'Fig 3. Response length and perceived information quality. (A) Eight-item DISCERN sum; (B) GQS. Each point represents one of the 100 responses. Platform-specific and pooled associations are reported separately in supplementary tables. No fitted trend is shown; pooled patterns may reflect between-platform differences.','Stage 4 response_level_100.csv (Stage 2 quality and Stage 3 word counts reconciled)')
scatter_pair('Fig4',['mDISCERN','GQS'],['final_accurate_fraction','final_accurate_fraction'],['Eight-item DISCERN sum','Global Quality Score'],['Fully accurate unit fraction','Fully accurate unit fraction'],[(-.025,1.035),(-.025,1.035)],'Fig 4. Perceived information quality and factual accuracy. (A) Eight-item DISCERN sum; (B) GQS. Each point represents one response (n=100). Accuracy is the number of fully accurate assessment units divided by factual units in that response, based on expert consensus. These descriptive plots do not establish a within-platform association or causality; adjusted results are reported separately.','Stage 4 response_level_100.csv')
# S1 Fig formerly S2: strict plus semicolon sensitivity; all points and mean key.
both=data(3,'readability_both_rules.csv');fig,axs=plt.subplots(1,2,figsize=(7.4,3.8),sharey=True);fig.subplots_adjust(left=.11,right=.97,bottom=.21,top=.85,wspace=.15)
ymin=min(both.FRES.min()-5,-10);ymax=max(both.FRES.max()+5,65)
for j,(mode,title) in enumerate([('strict','Strict sentence boundaries'),('semicolon','Semicolons included')]):
 ax=axs[j];distribution(ax,both[both['mode']==mode],'FRES',(ymin,ymax));ax.set_title(title,fontsize=9,pad=8);panel(ax,'AB'[j]);
axs[0].set_ylabel('Flesch Reading Ease Score');fig.legend(handles=[Line2D([0],[0],marker='o',linestyle='none',color='#647681',markersize=4,label='Individual response'),Line2D([0],[0],marker='D',linestyle='none',markeredgecolor='#172C37',markerfacecolor='white',markersize=5,label='Mean')],loc='lower center',bbox_to_anchor=(.5,.015),ncol=2,frameon=False)
save(fig,'S1_Fig','S1 Fig. Flesch Reading Ease Score by platform under two sentence boundary rules. (A) Strict punctuation rule; (B) additionally counting semicolons. All 25 individual responses per platform are shown. Boxes, whiskers and open diamonds have the same definitions as Fig 2. FRES is not truncated at 0 or 100. Replaces former S2 Fig.','Stage 3 readability_both_rules.csv')
# S2 Fig formerly S3: full numerical matrix from actual stage 3 coefficients, no p significance markings.
co=data(3,'Table_I_revised_correlations.csv'); keys=['mDISCERN','GQS','words','sentences','characters_including_whitespace','FRES','FKGL','SMOG_exploratory','GFI','CLI','lexical_density']; labels=['DISCERN','GQS','Words','Sentences','Characters','FRES','FKGL','SMOG*','GFI','CLI','Lex. density'];mat=np.eye(len(keys))
for row in co.itertuples(): i,j=keys.index(row.variable_1),keys.index(row.variable_2);mat[i,j]=mat[j,i]=row.rho
assert len(co)==55 and np.allclose(mat,mat.T)
fig,ax=plt.subplots(figsize=(7.4,6.45));fig.subplots_adjust(left=.23,right=.87,bottom=.23,top=.97);im=ax.pcolormesh(np.arange(12)-.5,np.arange(12)-.5,mat,cmap='RdBu_r',vmin=-1,vmax=1,shading='flat',rasterized=False);ax.set_xlim(-.5,10.5);ax.set_ylim(10.5,-.5);ax.set_aspect('equal');ax.set_xticks(range(11),labels,rotation=50,ha='right',rotation_mode='anchor');ax.set_yticks(range(11),labels)
for i in range(11):
 for j in range(11):ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(mat[i,j])>.57 else '#17232B')
for sp in ax.spines.values():sp.set_visible(False)
cax=fig.add_axes([.90,.26,.025,.64]);cb=fig.colorbar(im,cax=cax,ticks=[-1,-.5,0,.5,1]);cb.set_label('Spearman ρ',fontsize=9);cb.solids.set_rasterized(False)
fig.text(.23,.035,'* SMOG: exploratory estimates for short texts.',fontsize=9)
save(fig,'S2_Fig','S2 Fig. Pooled response-level Spearman correlations among quality, readability and text structure (n=100). Each cell displays the coefficient to two decimal places. SMOG estimates are exploratory because no response reached 30 sentences. Correlations are descriptive; the question-block bootstrap intervals are supplied in supplementary Table I. Replaces former S3 Fig.','Stage 3 Table_I_revised_correlations.csv')
# Main tables, transposed to avoid cramped columns and retain full editable values.
def num(v,d=2): return f'{v:.{d}f}'
def pct(v): return f'{100*v:.1f}%'
def pval(v):return '<0.001' if v<.001 else f'{v:.3f}'
def mean_sd(row):return f'{row["mean"]:.2f} ± {row["sd"]:.2f}'
def miqr(row):return f'{row["median"]:.2f} ({row["q1"]:.2f}–{row["q3"]:.2f})'
main=[]
def main_table(n,title,headers,rows,note,source):
 main.append((n,title,headers,rows,note,source));pd.DataFrame(rows,columns=headers).to_csv(O/'main_tables_csv'/f'Table_{n}.csv',index=False)
main_table(1,'Study design and analytic populations',['Component','Description'],[
 ['Questions and responses','25 parent-oriented questions; 4 platforms; 100 archived responses'],['Collection interval','April–May 2026; exact dates and backend versions unavailable'],['Original quality assessment','8 specialists; 800 ratings (8 DISCERN items and GQS per response)'],['Primary quality analysis','696 ratings; 7 specialists; 100 responses'],['Quality exclusions','R3: 100 ratings; R4-Q5: 4 ratings with uncertain mapping'],['Sensitivity analyses','600 ratings (exclude R3 and R4); 700 ratings (exclude R3 only)'],['Readability','100 responses; strict punctuation and semicolon sensitivity'],['Independent factual accuracy','2 specialists; 698 units each; 100 responses'],['Consensus','171 units and 55 responses adjudicated'],['Factual units','653 factual units; 45 nonfactual units excluded from accuracy denominator'],['Source review','218 records: 117 specific, 94 generic, 7 without attribution']],'The question is the matching block for comparisons across platforms. R4 mapping remains uncertain. Accuracy and source evaluation were added during revision.','Stages 1 and 4 locked data and results')
rows=[]
for metric in ['mDISCERN','GQS']:
 for label,fmt in [('Mean ± SD',mean_sd),('Median (Q1–Q3)',miqr)]:
  rows.append([f'{metric}: {label}']+[fmt(qc.query('dataset==696 and outcome==@metric and platform==@p').iloc[0]) for p in P])
 rows.append([f'{metric}: mean (95% CI)']+[f'{x["mean"]:.2f} ({x.mean_ci_low:.2f}–{x.mean_ci_high:.2f})' for p in P for _,x in qc.query('dataset==696 and outcome==@metric and platform==@p').iterrows()])

main_table(2,'Perceived information quality by platform',['Measure']+P,rows,'25 response means per platform; 174 individual ratings per platform. Each response mean uses available raters (six for Q5, seven otherwise). CIs are question-block bootstrap intervals. Global Friedman tests: '+ '; '.join(f'{v.outcome} p {pval(v.p)}, Kendall W = {v.kendall_W:.3f}' for v in f2.query('dataset==696 and family=="quality"').itertuples()) + '. P values are nominal. mDISCERN denotes the eight-item sum, not the five-item modified instrument.','Stage 2 descriptive_response_level.csv and friedman.csv')
rows=[]
for metric,label in [('words','Words'),('sentences','Sentences'),('characters_including_whitespace','Characters (incl. whitespace)'),('FRES','FRES'),('FKGL','FKGL'),('GFI','Gunning Fog'),('CLI','Coleman–Liau'),('lexical_density','Lexical density (%)')]:
 rows.append([label]+[mean_sd(rd.query('mode=="strict" and metric==@metric and platform==@p').iloc[0]) for p in P]+[pval(f3.query('mode=="strict" and metric==@metric').p.iloc[0])])
main_table(3,'Readability and text structure by platform',['Measure']+P+['Global p'],rows,'Mean ± SD; 25 responses per platform. Strict sentence rule: period, question mark or exclamation mark. Global Friedman p values are nominal. SMOG is reported only as an exploratory estimate in supplementary tables D, E and L. FRES = Flesch Reading Ease; FKGL = Flesch–Kincaid Grade Level; GFI = Gunning Fog Index; CLI = Coleman–Liau Index.','Stage 3 descriptive.csv and friedman.csv')
final=ac.query('assessment=="final"').set_index('platform'); cols=P+['All'];rows=[]
for label,key in [('Responses','responses'),('Assessment units','units'),('Factual units','checkable'),('Fully accurate','accurate'),('Partly accurate/misleading','partial'),('Incorrect','incorrect'),('Unverifiable category','unverifiable_category'),('Nonfactual (excluded)','nonfactual'),('Units with false component','false_flag'),('Units with unverifiable component','unverifiable_flag'),('Responses with false component','responses_any_false'),('Responses with potential harm','responses_any_harm')]:
 rows.append([label]+[str(int(final.loc[p,key])) for p in cols])
rows.insert(4,['Fully accurate, % (95% CI)']+[f'{100*final.loc[p,"accurate_micro"]:.1f} ({100*final.loc[p,"lo"]:.1f}–{100*final.loc[p,"hi"]:.1f})' for p in cols])
rows.insert(5,['Mean response accuracy (%)']+[f'{100*final.loc[p,"mean_response_fraction"]:.1f}' for p in cols])
main_table(4,'Expert consensus on factual accuracy and potential harm',['Measure']+cols,rows,'Counts unless stated otherwise. Fully accurate proportion uses factual units as denominator; question-block bootstrap CIs are conditional on the assessed responses. Mean response accuracy weights the 25 responses equally within each platform. The false/unverifiable component flags may overlap the partial category. Potential harm is an expert assessment, not an observed clinical outcome.','Stage 4 accuracy_by_platform.csv')
att=att.set_index('platform');rows=[]
for label,key in [('Total review records',None),('Specific attributions','specific'),('Generic source statements','generic'),('No attribution','no_attribution'),('Identified source','identified'),('Source not located','not_located'),('Ambiguous identity','ambiguous'),('Fully supports claim','specific_support'),('Partly supports claim','specific_partial'),('Does not support/contradicts','specific_nonsupport'),('Support cannot be assessed','specific_cannot_assess')]:
 rows.append([label]+[str(int(att.loc[p,key] if key else att.loc[p,['specific','generic','no_attribution']].sum())) for p in cols])
main_table(5,'Source identity and claim support by platform',['Measure']+cols,rows,'Counts are attribution records, not unique publications. Identity and support rows refer only to specific attributions (n=117); generic source statements and non-attribution rows are excluded. Not located does not establish fabrication. Results reflect expert consensus.','Stage 4 attribution_and_safety_by_platform.csv')
# Word: one main table per page, landscape only to preserve legible columns.
doc=Document(); sec=doc.sections[0];sec.page_width=Inches(11.7);sec.page_height=Inches(8.3);sec.top_margin=Inches(.65);sec.bottom_margin=Inches(.65);sec.left_margin=Inches(.75);sec.right_margin=Inches(.75)
normal=doc.styles['Normal'];normal.font.name='Arial';normal.font.size=Pt(10);normal.paragraph_format.space_after=Pt(5)
for n,title,headers,rows,note,source in main:
 if n>1:doc.add_page_break()
 p=doc.add_paragraph();run=p.add_run(f'Table {n}. {title}');run.bold=True;run.font.size=Pt(13)
 table=doc.add_table(rows=1,cols=len(headers));table.alignment=WD_TABLE_ALIGNMENT.CENTER;table.autofit=False
 widths=([2.55,7.65] if n==1 else [2.55]+[(10.2-2.55)/(len(headers)-1)]*(len(headers)-1));
 for i,w in enumerate(widths):table.columns[i].width=Inches(w)
 for j,h in enumerate(headers):table.rows[0].cells[j].text=h
 for row in rows:
  cells=table.add_row().cells
  for j,v in enumerate(row):cells[j].text=str(v)
 for i,row in enumerate(table.rows):
  for j,c in enumerate(row.cells):
   c.width=Inches(widths[j]);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   tcPr=c._tc.get_or_add_tcPr();shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E9EEF2' if i==0 else 'FFFFFF');tcPr.append(shade)
   for p in c.paragraphs:
    p.paragraph_format.space_before=Pt(2.5);p.paragraph_format.space_after=Pt(2.5);p.paragraph_format.line_spacing=1.0;p.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 or n==1 else WD_ALIGN_PARAGRAPH.CENTER
    for rr in p.runs:rr.font.name='Arial';rr.font.size=Pt(9.5);rr.bold=i==0
  trPr=row._tr.get_or_add_trPr();cant=OxmlElement('w:cantSplit');trPr.append(cant)
  if i==0: repeat=OxmlElement('w:tblHeader');trPr.append(repeat)
 p=doc.add_paragraph(note);p.runs[0].font.size=Pt(9)
doc.save(O/'Main_Tables_Editable.docx')
# Supplement: original A content from source, B from frozen archive; rebuild every original letter A–L; additional M–T cover new analyses.
supp=[]
def sup(name,df,source,desc):
 df.to_csv(O/'supplementary_tables'/f'{name}.csv',index=False);supp.append([name+'.csv',len(df),len(df.columns),source,desc])
def grab(name,s,file,desc,query=None,cols=None):
 d=data(s,file);d=d.query(query) if query else d;d=d[cols] if cols else d;sup(name,d,f'Stage {s}/{file}',desc)
original=Document(B/'S1_Text.docx'); t=original.tables[0]; question_df=pd.DataFrame([[c.text for c in rr.cells] for rr in t.rows[1:]],columns=[c.text for c in t.rows[0].cells]);assert len(question_df)==25
sup('Table_A_questions',question_df,'Original S1_Text.docx Table A','Question set, domains and rationale; verbatim.')
sup('Table_B_responses',locked[['question','platform','response_id','response_text','sha256']].sort_values(['question','platform']),'Stage 1/responses_100.csv','All frozen responses; original text retained.')
grab('Table_C_quality_pairwise',2,'wilcoxon_pairs.csv','All primary and sensitivity quality comparisons, including item/subscale analyses.')
grab('Table_D_readability_global',3,'friedman.csv','Global paired tests; both rules, SMOG flagged exploratory.')
grab('Table_E_readability_pairwise',3,'pairwise_holm.csv','All paired tests and Holm adjustment within rule/metric.')
grab('Table_F_ICC',2,'icc.csv','Overall and per-platform ICC, complete balanced panels, all scenarios.')
grab('Table_G_quality_sensitivity_global',2,'friedman.csv','Replaces unpaired Kruskal–Wallis with matched question comparisons.')
grab('Table_G2_quality_descriptive',2,'descriptive_response_level.csv','All outcomes, including item scores, subscale sums and sensitivity datasets.')
grab('Table_G3_rating_level_descriptive',2,'descriptive_rating_level.csv','Individual-rating summaries; not independent inference.')
grab('Table_H_mixed_coefficients',2,'mixed_coefficients.csv','Crossed random-intercept mixed models, with/without word count.')
grab('Table_H2_mixed_pairs',2,'mixed_pairs.csv','Model contrasts with Holm adjustment.')
grab('Table_H3_model_diagnostics',2,'mixed_diagnostics.csv','Convergence, variance components and warnings.')
grab('Table_H4_cluster_robust',2,'question_cluster_robust_check.csv','Alternative question fixed-effects regression.')
grab('Table_H5_residual_diagnostics',2,'conditional_residual_diagnostics.csv','Conditional residual and prediction range checks.')
grab('Table_I_correlations',3,'correlation_question_bootstrap.csv','Pooled correlations and question-cluster bootstrap intervals.')
grab('Table_I2_length_correlations',2,'length_correlations.csv','Pooled and platform-specific length correlations, all scenarios.')
grab('Table_I3_pooled_nominal_tests',3,'Table_I_revised_correlations.csv','Legacy-format nominal and BH p values; exploratory due to clustering.')
cols=['rater_id','question','platform','D1','D2','D3','D4','D5','D6','D7','D8','GQS','mDISCERN_recomputed','include_primary_696','include_sensitivity_600','include_sensitivity_700'];sup('Table_J_rater_scores',raw[cols],'Stage 1/scores_all_800_audit.csv','All original coded ratings with inclusion flags; not original identifiable forms.')
grab('Table_J2_rater_diagnostics',2,'rater_diagnostics.csv','Score variability and repetitive patterns.')
grab('Table_K_model_provenance',5,'Table_K_model_provenance.csv','Archived labels and unknown model versions; no inferred backend version.')
grab('Table_L_response_level',3,'Table_L_revised.csv','Corrected response metrics and quality scores; SMOG marked exploratory.')
grab('Table_L2_readability_rules',3,'readability_both_rules.csv','Both punctuation rules and all intermediate counts.')
grab('Table_L3_readability_descriptive',3,'descriptive.csv','Descriptive metrics, confidence intervals, both rules.')
grab('Table_L4_grade_thresholds',3,'grade_thresholds.csv','Grade 6 and 8 threshold summaries.')
grab('Table_L5_fragment_sensitivity',3,'trailing_fragment_sensitivity.csv','Unpunctuated terminal fragment sensitivity.')
grab('Table_L6_old_new_audit',3,'original_Table_L_comparison.csv','Original-to-recomputed metric changes.')
grab('Table_M_accuracy_platform',4,'accuracy_by_platform.csv','Independent and consensus results, denominators and uncertainty.')
grab('Table_M2_accuracy_global',4,'paired_global.csv','Paired global tests.')
grab('Table_M3_accuracy_pairs',4,'paired_comparisons.csv','Paired contrasts; multiplicity-adjusted p values.')
grab('Table_M4_expert_sensitivity',4,'expert_sensitivity.csv','Independent-expert sensitivity analyses.')
grab('Table_N_expert_agreement',4,'independent_agreement.csv','Pre-consensus agreement and question-block intervals.')
grab('Table_N2_agreement_confusion',4,'agreement_confusion.csv','Pre-consensus contingency counts.')
grab('Table_O_source_validity',4,'attribution_and_safety_by_platform.csv','Attribution and response-level safety summary.')
grab('Table_O2_attribution_cross_tab',4,'attribution_cross_tab.csv','Identity and claim support, by platform.')
grab('Table_P_accuracy_correlations',4,'accuracy_correlations.csv','Exploratory pooled and within-platform associations.')
grab('Table_P2_adjusted_associations',4,'adjusted_associations.csv','Conditional associations; prediction bounds noted.')
grab('Table_Q_integrated_response_level',4,'response_level_100.csv','Numeric/ coded integrated response-level data for figures and analyses.')
unit=data(1,'accuracy_units_698.csv');sup('Table_R_accuracy_units',unit[['claim_id','response_id','question','platform','original_unit','E1_accuracy','E1_false','E1_unverifiable','E1_harm','E2_accuracy','E2_false','E2_unverifiable','E2_harm','final_accuracy','final_false','final_unverifiable','final_harm','adjudicated']],'Stage 1/accuracy_units_698.csv','Coded independent and consensus judgments; free-text reviewer notes omitted pending release review.')
cit=data(1,'citation_consensus_218.csv');sup('Table_S_source_records',cit[['question','platform','Parent claim ID','Response ID','Source suffix (1, 2, ...)','Specific attribution as stated','Final identity','Final support']],'Stage 1/citation_consensus_218.csv','Consensus identity/support; supporting locators remain in Stage 1 internal records.')
grab('Table_S2_target_source_verification',4,'target_source_verification.csv','Targeted independent source verification (Q15, Q16, Q22).')
grab('Table_T_scale_items',5,'original_scale_and_instructions.csv','Study-specific scoring field descriptions; see RIGHTS.md for the original instrument.')
pd.DataFrame(supp,columns=['file','rows','columns','source','description']).to_csv(O/'supplementary_table_index.csv',index=False)
pd.DataFrame(qa,columns=['figure','width_px','height_px','dpi','size_MB','actual_font','bbox_inside_canvas','tiff_format','svg_content']).to_csv(O/'figure_QA.csv',index=False)
pd.DataFrame(src,columns=['figure','source']).to_csv(O/'figure_source_register.csv',index=False)
pd.DataFrame([(f'Table {n}',source) for n,_,_,_,_,source in main],columns=['table','source']).to_csv(O/'main_table_source_register.csv',index=False)
(O/'Figure_Legends.md').write_text('\n\n'.join(c for _,c in legends)+'\n',encoding='utf8')
(O/'reviewer_figure_crosswalk.csv').write_text('original_item,revised_item,action\nFig 1,Fig 1,Measured contained boxes; complete revised workflow\nFig 2,Fig 2,All individual points; open diamond defined as mean; no unexplained triangle\nFig 3,Fig 3,Response-level scatter; no unsupported fitted trend\nNew,Fig 4,Quality and factual accuracy descriptive scatter\nS2 Fig,S1 Fig,Raw points and defined mean; strict and semicolon rules\nS3 Fig,S2 Fig,All correlation cells numerically labelled; SMOG caveat\n',encoding='utf8')
(O/'environment.json').write_text(json.dumps(dict(python=sys.version,platform=platform.platform(),numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__,font=chosen,seed=42,source_archives={s:sha(next(B.glob(f'PLOS_ONE_Stage{s}_*r01.zip')).read_bytes()) for s in range(1,6)},original_supplement_sha256=sha((B/'S1_Text.docx').read_bytes())),indent=2))
(O/'README.md').write_text(f'''# Stage 6 — Reproduced figures and tables

Reproduction outputs from archived study data. Generated from the five frozen stage ZIPs, all {len(checks)} internal hash entries verified. The original supplementary Table A is transcribed verbatim from S1_Text.docx. Cross-stage numeric/ID checks passed for all 100 responses; no new statistical tests or changes to previous analysis decisions.

## Outputs
- Main_Tables_Editable.docx: five editable tables; CSV mirrors and source register. Table 2 reports response-level summaries and global tests; Table 3 moves short-text SMOG to supplements. Tables 4–5 separate factual accuracy from source validity. Main tables are landscape working assets; place in the revised manuscript at Stage 7.
- Figures: four main and two supplementary, TIFF RGB/LZW at 300 dpi, SVG editable vector source, PNG previews. Former S2 Fig → S1 Fig; former S3 Fig → S2 Fig. Numbering and citations will be reconciled during manuscript assembly. Figure captions in Figure_Legends.md (not embedded in TIFF). No fitted line or causal claim in scatter plots; Fig 4 shows individual responses rather than repeating the platform aggregate table.
- Supplementary tables: {len(supp)} CSVs, including every original A–L table family and new M–T families. Table G uses paired analyses instead of unpaired Kruskal–Wallis, Table H uses mixed models instead of inconsistent original fixed-effect model. Detailed datasets are kept in CSV rather than duplicated in a large Word supplement. Stage 7/8 will map these into PLOS supporting-file identifiers and assess sharing permissions. Coded source data are not automatically approved for public release; original identifiable rating forms are excluded. Full internal source locators/notes remain in earlier locked stages.
- Python source: build_stage6.py. Run `python build_stage6.py INPUT_DIRECTORY OUTPUT_DIRECTORY` with the five original stage ZIPs and S1_Text.docx in INPUT_DIRECTORY. Installed package versions and source archive hashes recorded in environment.json. Output manifests are generated after visual QA.

## Artwork specifications and limits
Official PLOS ONE figure instructions checked on 22 December 2026: https://journals.plos.org/plosone/s/figures ; 300–600 dpi, 789–2250 px width at 300 dpi, maximum height 2625 px at 300 dpi, <10 MB, TIFF/EPS, specified fonts Arial/Times/Symbol at 8–12 pt. TIFF dimensions, RGB, LZW compression and decode verified; SVG contains no image elements. Actual font is {chosen}; original Arial/Times was not available if substituted, so font compliance is not certified. SVG supplied for editing, not as PLOS main figure upload. PLOS NAAS external preflight not run. Final journal checks, source rights, ethical/data sharing status and author approval remain for Stage 8. All scientific values derived from frozen data; no independently conducted external review is claimed.
''',encoding='utf8')
print(f'Built {len(qa)} figures, {len(main)} main tables, {len(supp)} supplemental tables; verified {len(checks)} upstream hashes. Font: {chosen}')
