"""Export compact, data-backed ATLAS publication assets. No Git operations."""
from pathlib import Path
import argparse, hashlib, html, json, shutil, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'docs/assets'
RESULTS = ROOT / 'results/gnss'
OUT = ROOT / 'out/gnss'
PREVIEW = ROOT / 'docs/preview'
MODELS = ['IDW','Local Kriging','CalibratedKriging','TrendResidual','GeometryAwareFusion','GraphConditionedFusion']
LABEL = {'CalibratedKriging':'Calibrated Kriging','TrendResidual':'Trend residual','GeometryAwareFusion':'Geometry fusion','GraphConditionedFusion':'Graph fusion','Local Kriging':'Local Kriging','IDW':'IDW'}
COLORS = ['#8192a4','#b5c3cc','#248798','#c3843b','#8d78b8','#3e5d78']
EXPORT = {
 'direct_training':['results_seed42.csv','summary_seed42.csv'],
 'relational':['results_seed42.csv','summary_seed42.csv'],
 'coverage_generalization':['results.csv','summary.csv','regional_summary.csv','distance_summary.csv','coverage_audit.csv'],
 'multiscale_reconstruction':['results.csv','summary.csv','regional_summary.csv','calibration_summary.csv'],
 'coverage_aware_fusion':['results.csv','summary.csv','regional_summary.csv','configuration.json'],
 'independent_validation':['results.csv','overall_summary.csv','daily_summary.csv','condition_summary.csv','regional_summary.csv','paired_comparisons.csv','coverage_audit.csv'],
 'predictive_uncertainty':['interval_calibration.csv','overall_summary.csv','daily_summary.csv','condition_summary.csv','regional_summary.csv','distance_summary.csv','case_balanced_summary.csv'],
 'adaptive_uncertainty':['calibration.csv','overall_summary.csv','condition_summary.csv','daily_summary.csv','regional_summary.csv','validation_difficulty.csv'],
 'physics_aware_reconstruction':['results.csv','overall_summary.csv','condition_summary.csv','regional_summary.csv','daily_summary.csv','selected_models.csv','measurement_audit.csv'],
}

def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.labelcolor':'#314158','text.color':'#172b40','axes.edgecolor':'#bdc9d4','xtick.color':'#314158','ytick.color':'#314158','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})

def save(fig,name):
    fig.savefig(ASSETS/name,dpi=170,bbox_inches='tight',pad_inches=.18)
    plt.close(fig)


def get_summary(family,name):
    p = OUT/family/name
    return pd.read_csv(p if p.is_file() else RESULTS/family/name)


def charts():
    overall=get_summary('independent_validation','overall_summary.csv')
    daily=get_summary('independent_validation','daily_summary.csv')
    cond=get_summary('independent_validation','condition_summary.csv')
    regional=get_summary('independent_validation','regional_summary.csv')
    unc=get_summary('predictive_uncertainty','condition_summary.csv')
    ms=get_summary('multiscale_reconstruction','summary.csv')
    # Each plotted metric comes from a saved summary, not synthetic data.
    fig,ax=plt.subplots(figsize=(10.4,4.9),layout='constrained')
    pivot=overall.pivot(index='model',columns='context',values='rmse').loc[MODELS]
    x=np.arange(len(pivot)); w=.34
    for j,(b,c) in enumerate(zip([500,3500],['#8ba4ba','#147e85'])):
        bars=ax.bar(x+(j-.5)*w,pivot[b],w,label=f'{b:,} observations',color=c)
        ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=8)
    ax.set_xticks(x,[LABEL[m] for m in pivot.index],rotation=14,ha='right'); ax.set_ylabel('Mean case RMSE (TECU)'); ax.set_ylim(0,pivot.max().max()*1.23); ax.legend(frameon=False,ncol=2); ax.grid(axis='y',alpha=.14); ax.set_axisbelow(True)
    ax.set_title('Independent-date reconstruction benchmark\nFour unseen dates · 83 region–epoch cases per budget',loc='left',pad=12,fontsize=12)
    save(fig,'independent_rmse.png')
    fig,ax=plt.subplots(figsize=(9.7,4.2),layout='constrained')
    p=daily[daily.context.eq(3500)].pivot(index='date',columns='model',values='rmse'); x=np.arange(len(p))
    for j,(m,c) in enumerate([('CalibratedKriging','#91a5ba'),('TrendResidual','#147e85')]):
        bars=ax.bar(x+(j-.5)*.34,p[m],.34,label=LABEL[m],color=c); ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
    ax.set_xticks(x,p.index); ax.set_ylabel('Mean case RMSE (TECU)'); ax.set_ylim(0,p[['CalibratedKriging','TrendResidual']].max().max()*1.25); ax.set_title('Generalization across four dates | 3,500 observations',loc='left'); ax.legend(frameon=False); ax.grid(axis='y',alpha=.14);ax.set_axisbelow(True)
    save(fig,'cross_date_rmse.png')
    fig,ax=plt.subplots(figsize=(9.7,4.2),layout='constrained')
    p=ms.pivot(index='model',columns='context',values='rmse'); order=['IDW','Local Kriging','CalibratedKriging','GlobalTrend','TrendResidual'];p=p.loc[order];x=np.arange(len(p))
    for j,(b,c) in enumerate([(500,'#8ba4ba'),(3500,'#147e85')]):
        bars=ax.bar(x+(j-.5)*.35,p[b],.35,label=f'{b:,} observations',color=c); ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
    ax.set_xticks(x,[LABEL.get(m,'Global trend') for m in order],rotation=10,ha='right');ax.set_ylabel('Mean case RMSE (TECU)');ax.set_ylim(0,p.max().max()*1.25);ax.set_title('Development benchmark | 11 May 2024',loc='left');ax.legend(frameon=False);ax.grid(axis='y',alpha=.14);ax.set_axisbelow(True)
    save(fig,'multiscale_rmse.png')
    fig,ax=plt.subplots(figsize=(9.5,4.1),layout='constrained')
    u=unc[(unc.model=='TrendResidual')&(unc.method=='DistanceConditioned')&np.isclose(unc.level,.95)].copy()
    u=u.sort_values(['context','condition']); x=np.arange(len(u)); bars=ax.bar(x,u.coverage_pct,color=['#147e85' if k=='reference' else '#c3843b' for k in u.condition],width=.62)
    ax.axhline(95,color='#273a4b',ls='--',lw=1.3,label='Nominal 95%');ax.bar_label(bars,fmt='%.2f%%',padding=3);ax.set_xticks(x,[f'{r.context:,}\n{r.condition.replace("_"," ")}' for r in u.itertuples()]);ax.set_ylim(0,110);ax.set_ylabel('Empirical coverage (%)');ax.legend(frameon=False);ax.set_title('Uncertainty calibration: aggregate performance hides storm undercoverage',loc='left',fontsize=12);ax.grid(axis='y',alpha=.14);ax.set_axisbelow(True)
    save(fig,'uncertainty_coverage.png')
    fig,ax=plt.subplots(figsize=(8.8,3.1),layout='constrained')
    r=regional[(regional.context==3500)&(regional.model=='TrendResidual')].sort_values('cases');bars=ax.barh(r.region.str.replace('_',' '),r.cases,color=['#c3843b','#819db4','#147e85']);ax.bar_label(bars,fmt='%d',padding=4);ax.set_xlim(0,52);ax.set_xlabel('Eligible region–epoch cases (of 48 possible per region)');ax.set_title('Geographical validation coverage',loc='left');save(fig,'validation_coverage.png')
    return overall


def copy_results():
    copied=[]
    for family,names in EXPORT.items():
        for name in names:
            src=OUT/family/name
            if not src.is_file(): continue
            if src.stat().st_size>10_000_000:
                print('SKIP oversized summary',src);continue
            dst=RESULTS/family/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);copied.append(str(dst.relative_to(ROOT)))
    return copied


def export_satellite_map(meta, destination):
    # Pierce points by constellation, NOT satellite orbital coordinates.
    source_name=Path(meta['source']).name
    source=next((OUT/p/source_name for p in ('real_los','independent_observations') if (OUT/p/source_name).is_file()),None)
    if source is None: return None
    wanted=['gdlat','glon','gnss_type','sat_id','gps_site','gdlatr','gdlonr','tec']
    df=pd.read_csv(source,usecols=lambda s:s in wanted,dtype={'gps_site':str,'gnss_type':str,'sat_id':str})
    if not set(wanted[:5]).issubset(df): return None
    for key in ['gdlat','glon','gdlatr','gdlonr','tec']:
        if key in df:df[key]=pd.to_numeric(df[key],errors='coerce')
    df=df[df.gdlat.between(-90,90)&np.isfinite(df.glon)&df.gnss_type.notna()&df.sat_id.notna()].copy()
    df['gnss_type']=df.gnss_type.str.strip().str.upper();df=df[df.gnss_type.ne('')];df['glon']=(df.glon+180)%360-180
    if df.empty:return None
    group=df.groupby('gnss_type').agg(observations=('sat_id','size'),distinct_satellites=('sat_id','nunique')).reset_index()
    fig,axes=plt.subplots(1,2,figsize=(13,4.6),layout='constrained',gridspec_kw={'width_ratios':[2,1]})
    ax=axes[0]
    for i,(name,part) in enumerate(df.groupby('gnss_type')):
        ax.scatter(part.glon,part.gdlat,s=2,alpha=.5,label=name,color=plt.get_cmap('tab10')(i%10),rasterized=True)
    if {'gdlatr','gdlonr'}.issubset(df):
        receivers=df.dropna(subset=['gdlatr','gdlonr']).drop_duplicates('gps_site')
        ax.scatter((receivers.gdlonr+180)%360-180,receivers.gdlatr,s=7,facecolors='none',edgecolors='#152c42',linewidths=.35,label='Receiver location',alpha=.65)
    ax.set(xlim=(-180,180),ylim=(-90,90),xlabel='Longitude (degrees)',ylabel='Latitude (degrees)');ax.set_aspect('equal');ax.grid(alpha=.15);ax.legend(markerscale=3,fontsize=8,frameon=False,ncol=2,loc='lower left');ax.set_title('Ionospheric pierce points and receiver locations',loc='left')
    ax=axes[1];bars=ax.barh(group.gnss_type,group.distinct_satellites,color='#147e85');ax.bar_label(bars,padding=3);ax.set_xlim(0,max(1,group.distinct_satellites.max()*1.2));ax.set_xlabel('Distinct satellite IDs per constellation');ax.set_title('Observed satellite identities',loc='left');fig.suptitle(f"GNSS source snapshot | {meta['date']} {meta['hour_utc']:02d}:00 UTC",fontweight='bold');fig.suptitle(f"GNSS source snapshot | {meta['date']} {meta['hour_utc']:02d}:00 UTC\nFull retained source snapshot · pierce points are not orbital positions",fontweight='bold',fontsize=11)
    save(fig,destination);group.to_csv(ASSETS/(Path(destination).stem+'.csv'),index=False)
    return destination


def export_maps(max_snapshots):
    folders=[]
    for path in sorted((OUT/'global_reconstruction').glob('*/metadata.json')):
        folder=path.parent
        if not all((folder/f).is_file() for f in ['global_field.csv','observations.csv','global_reconstruction.png']):continue
        meta=json.loads(path.read_text());folders.append((folder,meta))
    if not folders:return []
    # Prefer reference and storm at noon, then other timestamps. Max avoids huge preview payloads.
    folders.sort(key=lambda x:(x[1]['date'] not in ['2024-03-17','2024-10-10'],x[1]['hour_utc']!=12,x[1]['date'],x[1]['hour_utc'],x[1]['context']))
    folders=folders[:max_snapshots]
    payload=[]
    for folder,meta in folders:
        key=re.sub(r'[^a-zA-Z0-9_-]','_',folder.name)
        image=key+'.png';shutil.copy2(folder/'global_reconstruction.png',ASSETS/image)
        field=pd.read_csv(folder/'global_field.csv');obs=pd.read_csv(folder/'observations.csv')
        layers=['vtec','calibrated_kriging','interval_width','nearest_observation_km','model_disagreement','outside_distance_support']
        if not set(layers+['latitude','longitude']).issubset(field):raise ValueError(f'Missing grid columns in {folder}')
        data={}
        for col in layers:
            values=field[col]
            if col=='outside_distance_support': values=values.astype(str).str.lower().isin(['true','1']).astype(int)
            grid=field.assign(_value=values).pivot(index='latitude',columns='longitude',values='_value').sort_index().sort_index(axis=1)
            data[col]=[[None if pd.isna(v) else round(float(v),4) for v in row] for row in grid.to_numpy()]
        sat=export_satellite_map(meta,key+'_constellations.png') if meta['hour_utc']==12 else None
        payload.append({'label':f"{meta['date']} {meta['hour_utc']:02d}:00 UTC · {meta['context']:,} observations · seed {meta['seed']}", 'meta':meta,'lat':grid.index.tolist(),'lon':grid.columns.tolist(),'layers':data,'obs':{c:obs[c].round(4).tolist() for c in ['latitude','longitude','vtec']},'image':image,'satellite':sat})
    payload.sort(key=lambda r:(r['meta']['date'],r['meta']['context'],r['meta']['seed'],r['meta']['hour_utc']))
    # Fixed color range across all rendered snapshots for fair time comparisons.
    PREVIEW.mkdir(parents=True,exist_ok=True)
    (PREVIEW/'snapshot_data.js').write_text('window.ATLAS_SNAPSHOTS = '+json.dumps(payload,allow_nan=False,separators=(',',':'))+';\n')
    try:
        from plotly.offline import get_plotlyjs
    except ImportError as exc:
        raise RuntimeError('Install plotly to build interactive preview: python -m pip install plotly') from exc
    (PREVIEW/'plotly.min.js').write_text(get_plotlyjs())
    shutil.copy2(ROOT/'scripts/preview_template.html',PREVIEW/'index.html')
    return payload


def update_readme(payload):
    p=ROOT/'README.md';text=p.read_text();start='<!-- GENERATED PREVIEW START -->';end='<!-- GENERATED PREVIEW END -->'
    if start not in text or end not in text: raise RuntimeError('README preview markers missing; refusing to overwrite')
    lines=['## Interactive model preview','', '[Open the preview source](docs/preview/index.html) · [Preview instructions](docs/preview/README.md)','', 'Run `python -m http.server 8000 --directory docs` and open `http://localhost:8000/preview/` for the interactive explorer. GitHub Pages can also serve the `docs/` directory. GitHub’s README itself does not execute JavaScript.','']
    if payload:
        lines += [f'{len(payload)} actual archived reconstruction snapshots are available in the explorer. Select a scientific layer or replay timestamps within a fixed date, budget, seed and interval level.','']
        selected=next((r for r in payload if r['meta']['date']=='2024-10-10' and r['meta']['hour_utc']==12 and r['meta']['context']==3500),payload[0])
        lines += [f"![Reconstructed field at {selected['label']}](docs/assets/{selected['image']})",'']
        sat=next((r for r in payload if r['satellite']),None)
        if sat:lines += ['### Constellation coverage','',f"![Observed GNSS constellations](docs/assets/{sat['satellite']})",'',f"{sat['label']}. Constellation panel uses the full retained source snapshot, not the selected context. Locations are ionospheric pierce points and receiver coordinates, not spacecraft orbits.",'']
    else:lines += ['The included static preview is based on the recorded reference reconstruction. Run the generator after producing local global-field exports to enable interactive map inspection.','']
    text=text.split(start,1)[0]+start+'\n'+'\n'.join(lines)+'\n'+end+text.split(end,1)[1];p.write_text(text)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--max-snapshots',type=int,default=20);parser.add_argument('--charts-only',action='store_true');args=parser.parse_args()
    if args.max_snapshots<1:parser.error('max-snapshots must be positive')
    ASSETS.mkdir(parents=True,exist_ok=True);RESULTS.mkdir(parents=True,exist_ok=True);style();copied=copy_results();charts()
    if not args.charts_only:
        payload=export_maps(args.max_snapshots)
        if payload:update_readme(payload)
        else:print('No local global-field exports found; preserving existing static preview.')
    assets=[p for p in ASSETS.iterdir() if p.is_file()];(ASSETS/'manifest.json').write_text(json.dumps({'source':'ATLAS local outputs and recorded terminal summaries','files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in assets if p.name!='manifest.json'}},indent=2))
    print(f'Exported {len(copied)} local result files. Review docs/assets, docs/preview and results/gnss. No Git changes staged.')

if __name__=='__main__':main()
