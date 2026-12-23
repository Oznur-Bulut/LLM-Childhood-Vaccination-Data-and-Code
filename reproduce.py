"""Reproduce from frozen coded data in a separate directory; never overwrite the archive."""
import argparse, hashlib, csv, os, shutil, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
DIRS=['PLOS_Stage1_Lock','PLOS_Stage2','PLOS_Stage3','PLOS_Stage4','PLOS_Stage5']
ZIPS=['PLOS_ONE_Stage1_Data_Lock_r01.zip','PLOS_ONE_Stage2_Quality_Reanalysis_r01.zip','PLOS_ONE_Stage3_Readability_Reanalysis_r01.zip','PLOS_ONE_Stage4_Accuracy_Citation_r01.zip','PLOS_ONE_Stage5_Methods_Reporting_Audit_r01.zip']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(p):
    for r in pd.read_csv(p/'output_manifest_sha256.csv').itertuples(index=False):
        f=p/r.file; assert f.stat().st_size==r.bytes and sha(f)==r.sha256,(p,r.file)
def archive(p,z):
    verify(p)
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as a:
        for f in sorted(p.iterdir()):a.write(f,f.name)
def remanifest(p):
    rows=[(f.name,f.stat().st_size,sha(f)) for f in sorted(p.iterdir()) if f.is_file() and f.name!='output_manifest_sha256.csv']
    pd.DataFrame(rows,columns=['file','bytes','sha256']).to_csv(p/'output_manifest_sha256.csv',index=False)
def compare(a,b):
    x=pd.read_csv(a,keep_default_na=False);y=pd.read_csv(b,keep_default_na=False)
    if x.shape!=y.shape or list(x)!=list(y):return False,'shape or columns'
    bad=[]
    for c in x:
        # Preserve literal NA/empty categories; allow numeric formatting differences.
        xn=pd.to_numeric(x[c],errors='coerce');yn=pd.to_numeric(y[c],errors='coerce')
        if ((x[c]=='')|xn.notna()).all() and ((y[c]=='')|yn.notna()).all():
            ok=np.allclose(xn,yn,rtol=1e-8,atol=1e-10,equal_nan=True)
        else:ok=x[c].astype(str).equals(y[c].astype(str))
        if not ok:bad.append(c)
    return not bad,'; '.join(bad)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--snapshot',action='store_true',help='Run each stage against frozen previous stages instead of cascading rerun outputs.');p.add_argument('--skip-figures',action='store_true');args=p.parse_args();out=args.output.resolve()
    if out.exists():raise SystemExit('Choose a new output directory.')
    if ROOT==out or ROOT in out.parents:raise SystemExit('Use a separate directory outside the repository.')
    out.mkdir(parents=True);work=out/'inputs';work.mkdir(); shutil.copy2(ROOT/'S1_Text.docx',work/'S1_Text.docx')
    for d,z in zip(DIRS,ZIPS):shutil.copytree(ROOT/d,work/d);archive(work/d,work/z)
    env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    def run(script,*argv):subprocess.run([sys.executable,str(ROOT/script),*map(str,argv)],check=True,env=env,cwd=work)
    result=[]
    def check(stage):
        rd=out/f'stage{stage}'; frozen=ROOT/DIRS[stage-1]
        for f in sorted(frozen.glob('*.csv')):
            if f.name=='output_manifest_sha256.csv':continue
            if not (rd/f.name).exists():result.append([stage,f.name,'archived only','Not produced by supplied analysis script']);continue
            ok,why=compare(rd/f.name,f);result.append([stage,f.name,'match' if ok else 'difference',why])
        pd.DataFrame(result,columns=['stage','file','status','details']).to_csv(out/'comparison.csv',index=False)
        if any(r[0]==stage and r[2]=='difference' for r in result):raise RuntimeError(f'Stage {stage} comparison differed; inspect comparison.csv.')
        if not args.snapshot:
            dst=work/DIRS[stage-1]
            for f in rd.iterdir():
                if f.is_file():shutil.copy2(f,dst/f.name)
            remanifest(dst);archive(dst,work/ZIPS[stage-1])
    run('run_stage2.py','--input',work/ZIPS[0],'--output',out/'stage2');run('verify_stage2.py','--input',work/ZIPS[0],'--output',out/'stage2');check(2)
    run('run_stage3.py',work,out/'stage3');run('verify_stage3.py',work,out/'stage3');check(3)
    run('run_stage4.py','--root',work,'--out',out/'stage4');check(4)
    if not args.skip_figures:run('build_stage6.py',work,out/'stage6')
    print('Reproduction complete; see comparison.csv. Archived-only evidence is not regenerated.')
if __name__=='__main__':main()
