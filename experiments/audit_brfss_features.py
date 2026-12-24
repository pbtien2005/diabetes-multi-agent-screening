"""Inspect all XPT column names and relevant feature coverage across BRFSS years."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import re
import zipfile

import fitz
import pandas as pd
from bs4 import BeautifulSoup

ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw'
OUT=ROOT/'reports/brfss_feature_audit'
BASE=['_AGE80','_BMI5','SEXVAR','GENHLTH','BPHIGH6','TOLDHI3','EXERANY2',
      'SMOKE100','CVDINFR4','CVDCRHD4','CVDSTRK3']
MORE=['SLEPTIM1','PHYSHLTH','MENTHLTH','DIFFWALK','EDUCA','_SMOKER3','_RFDRHV9',
      '_FRUTSU1','_VEGESU1','INCOME3','EMPLOY1','MARITAL','CHCKDNY2','CHECKUP1','MEDCOST1','BPMEDS1']
FEATURES=BASE+MORE
ALIASES={2021:{'_RFDRHV9':'_RFDRHV7','BPMEDS1':'BPMEDS'},
         2023:{'_RFDRHV9':'_RFDRHV8'}}
VALID={c:[1,2] for c in ['SEXVAR','TOLDHI3','EXERANY2','SMOKE100','CVDINFR4','CVDCRHD4',
                       'CVDSTRK3','DIFFWALK','_RFDRHV9','CHCKDNY2','MEDCOST1','BPMEDS1']}
VALID.update(GENHLTH=list(range(1,6)),BPHIGH6=[1,2,3,4],EDUCA=list(range(1,7)),
             _SMOKER3=[1,2,3,4],INCOME3=list(range(1,12)),EMPLOY1=list(range(1,9)),
             MARITAL=list(range(1,7)),CHECKUP1=[1,2,3,4,8])


def book_text(year):
    if year==2021:
        doc=fitz.open(RAW/'brfss_multiyear/codebook21_llcp-v2-508.pdf')
        text=' '.join(page.get_text() for page in doc)
    elif year==2023:
        with zipfile.ZipFile(RAW/'brfss_multiyear/codebook23_llcp-v2-508.zip') as z:
            text=BeautifulSoup(z.read(z.namelist()[0]),'lxml').get_text(' ',strip=True)
    else:
        text=BeautifulSoup((RAW/'codebook25_llcp-v2-508.html').read_bytes(),'lxml').get_text(' ',strip=True)
    return ' '.join(text.split())


def record(text,name):
    pattern=r'SAS Variable Name: '+re.escape(name)+r'\b.*?Question: (.*?) Value Value Label (.*?)(?=SAS Variable Name:|$)'
    found=re.search(pattern,text)
    return dict(question=found[1],value_text=found[2][:2400]) if found else None


def valid_mask(series,name):
    if name in VALID:
        return series.isin(VALID[name])
    if name=='_AGE80': return series.between(18,80)
    if name=='_BMI5': return series.between(1,9999)
    if name=='SLEPTIM1': return series.between(1,24)
    if name in ['PHYSHLTH','MENTHLTH']: return series.between(1,30)|series.eq(88)
    if name in ['_FRUTSU1','_VEGESU1']: return series.between(0,99998)
    raise ValueError(name)


def main():
    OUT.mkdir(exist_ok=True)
    summary={}; details=[]; questions={}
    for year in [2021,2023,2025]:
        path=next(RAW.rglob(f'LLCP{year}XPT.zip'))
        text=book_text(year)
        total=0; retained=0; positive=0; labels=Counter(); valid=Counter(); blanks=Counter(); observed={}
        with zipfile.ZipFile(path) as z:
            member=next(n for n in z.namelist() if n.strip().upper().endswith('.XPT'))
            with z.open(member) as source:
                with pd.read_sas(source,format='xport',chunksize=25000) as reader:
                    for chunk in reader:
                        columns=chunk.columns.tolist()
                        total+=len(chunk)
                        d=chunk.DIABETE4
                        labels.update(d.fillna(-1).astype(int).tolist())
                        eligible=d.isin([1,3,4]); retained+=int(eligible.sum()); positive+=int(d.eq(1).sum())
                        for name in FEATURES:
                            mapped=ALIASES.get(year,{}).get(name,name)
                            if mapped not in chunk: continue
                            series=chunk.loc[eligible,mapped]
                            valid[name]+=int(valid_mask(series,name).sum())
                            blanks[name]+=int(series.isna().sum())
                            if name in VALID:
                                observed.setdefault(name,set()).update(series.dropna().astype(int).unique().tolist())
        digest=hashlib.file_digest(path.open('rb'),'sha256').hexdigest()
        summary[year]=dict(raw_rows=total,retained_rows=retained,positive=positive,
                           labels=dict(labels),column_count=len(columns),columns=columns,
                           archive=str(path.relative_to(ROOT)),sha256=digest)
        questions[year]={}
        for name in FEATURES+['DIABETE4']:
            mapped=ALIASES.get(year,{}).get(name,name)
            if mapped in columns:
                rec=record(text,mapped)
                assert rec is not None,(year,mapped)
                questions[year][mapped]=rec
            if name=='DIABETE4': continue
            details.append(dict(feature=name,year=year,source_name=mapped if mapped in columns else None,
                                present=mapped in columns,identical_name=name in columns,
                                eligible=retained,valid_count=valid[name] if mapped in columns else 0,
                                valid_fraction=valid[name]/retained if mapped in columns else None,
                                blank_count=blanks[name] if mapped in columns else None,
                                observed_codes=sorted(observed.get(name,[]))))
        print(year,total,len(columns),'eligible',retained,flush=True)
    sets=[set(s['columns']) for s in summary.values()]
    summary['common_exact_names']=sorted(set.intersection(*sets))
    summary['missing_from_27_exact']={year:[c for c in FEATURES if c not in data['columns']]
                                     for year,data in summary.items() if isinstance(year,int)}
    (OUT/'audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (OUT/'codebook_evidence.json').write_text(json.dumps(questions,ensure_ascii=False,indent=2),encoding='utf-8')
    pd.DataFrame(details).to_csv(OUT/'coverage.csv',index=False)
    matrix=[]
    for c in sorted(set.union(*sets)):
        matrix.append(dict(variable=c,**{str(y):c in data['columns'] for y,data in summary.items() if isinstance(y,int)}))
    pd.DataFrame(matrix).to_csv(OUT/'all_columns.csv',index=False)
    print('exact column intersection',len(summary['common_exact_names']))


if __name__=='__main__':
    main()
