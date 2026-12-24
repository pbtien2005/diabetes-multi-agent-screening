"""Download one NHANES cycle's documented public components and audit joins."""
from pathlib import Path
import hashlib
import json
import requests
import pandas as pd
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/raw/nhanes_2021_2023'
COMPONENTS=['DEMO','BMX','BPXO','GHB','GLU','DIQ','TCHOL','HDL']


def main(cycle='2021'):
    out = ROOT / ('data/raw/nhanes_2021_2023' if cycle == '2021' else 'data/raw/nhanes_2017_2020')
    # Separate cycles remain separate cohorts, including their survey weights.
    global OUT
    OUT = out
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=[]
    tables={}
    session=requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=0.5,
                                                           status_forcelist=[429,500,502,503,504])))
    for component in COMPONENTS:
        name=f'{component}_L' if cycle == '2021' else f'P_{component}'
        url=f'https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{cycle}/DataFiles/{name}.xpt'
        path=OUT/f'{name}.xpt'
        if not path.exists():
            response=session.get(url,timeout=90)
            response.raise_for_status()
            if not response.content.startswith(b'HEADER RECORD'):
                raise ValueError(f'Expected XPT, got another response: {url}')
            path.write_bytes(response.content)
        table=pd.read_sas(path,format='xport')
        table=table.rename(columns={'WTMECPRP':'WTMEC2YR','WTSAFPRP':'WTSAF2YR'})
        assert table.SEQN.is_unique
        tables[component]=table
        manifest.append(dict(file=path.name,url=url,rows=len(table),columns=table.columns.tolist(),
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(component,len(table),flush=True)
    joined=tables['DEMO'][['SEQN','RIDAGEYR','RIAGENDR','RIDEXPRG','WTMEC2YR','SDMVPSU','SDMVSTRA']].copy()
    fields={'BMX':['BMXBMI','BMXWAIST'],'BPXO':['BPXOSY1','BPXOSY2','BPXOSY3','BPXODI1','BPXODI2','BPXODI3'],
            'GHB':['LBXGH'],'GLU':['LBXGLU','WTSAF2YR'],'DIQ':['DIQ010','DIQ050','DIQ070'],
            'TCHOL':['LBXTC'],'HDL':['LBDHDD']}
    for component,cols in fields.items():
        joined=joined.merge(tables[component][['SEQN']+cols],on='SEQN',how='left',validate='one_to_one')
    adult=joined.RIDAGEYR.ge(18) & joined.RIDEXPRG.ne(1)
    # No disease label is created here. Counts inform the subsequent label protocol.
    report={'total':len(joined),'adults_without_reported_pregnancy':int(adult.sum()),
            'adult_hba1c':int((adult & joined.LBXGH.notna()).sum()),
            'adult_hba1c_and_fasting_glucose':int((adult & joined.LBXGH.notna() & joined.LBXGLU.notna() & joined.WTSAF2YR.gt(0)).sum()),
            'adult_diq_counts':joined.loc[adult,'DIQ010'].value_counts(dropna=False).to_dict(),
            'adult_missing_per_feature':joined.loc[adult].isna().mean().to_dict(),
            'note':'One cycle, one-to-one NHANES SEQN joins. Pregnancy missing retained pending protocol.'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    report_path=ROOT/f'reports/nhanes_{cycle}_source_audit.json'
    report_path.write_text(json.dumps(report,indent=2),encoding='utf-8')
    joined.to_csv(OUT/'joined_for_audit.csv',index=False)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--cycle', choices=['2017','2021'], default='2021')
    main(parser.parse_args().cycle)
