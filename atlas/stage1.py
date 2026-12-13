"""Download, validate and visualize reference datasets. No model training yet."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen, Request
import shutil
import numpy as np
import rasterio
from rasterio.windows import Window
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .ionex import read_ionex

TILE='Copernicus_DSM_COG_10_N27_00_E088_00_DEM'
SOURCES={
 'terrain':f'https://copernicus-dem-30m.s3.amazonaws.com/{TILE}/{TILE}.tif',
 'vtec':'https://sideshow.jpl.nasa.gov/pub/iono_daily/IONEX_final/y2024/JPL0OPSFIN_20240010000_01D_02H_GIM.INX.gz',
 'stations':'https://files.igs.org/pub/station/general/IGSNetwork.json',
}
FILES={'terrain':'N27E088.tif','vtec':'JPL0OPSFIN_20240010000_01D_02H_GIM.INX.gz','stations':'IGSNetwork.json'}


def download(url,path):
    if path.exists() and path.stat().st_size:
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.part')
    try:
        with urlopen(Request(url,headers={'User-Agent':'ATLAS-research/0.1'}),timeout=90) as src, temp.open('wb') as dst:
            shutil.copyfileobj(src,dst)
        if not temp.stat().st_size:
            raise ValueError('Empty download')
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def stats(a):
    finite=a[np.isfinite(a)]
    if not finite.size:
        raise ValueError('No finite values')
    return {'shape':list(a.shape),'valid':int(finite.size),'missing':int(a.size-finite.size),'min':float(finite.min()),'max':float(finite.max()),'mean':float(finite.mean()),'std':float(finite.std())}


def terrain(path,out):
    with rasterio.open(path) as src:
        if not src.crs or not src.crs.is_geographic:
            raise ValueError('Expected geographic Copernicus grid')
        row,col=src.index(88.53,27.18)
        win=Window(col-256,row-256,512,512)
        if win.col_off<0 or win.row_off<0 or win.col_off+512>src.width or win.row_off+512>src.height:
            raise ValueError('Selected patch falls outside tile')
        a=src.read(1,window=win,masked=True).astype('float32').filled(np.nan)
        trans=src.window_transform(win)
        crs=src.crs
    info=stats(a)
    if info['missing']:
        raise ValueError('Reference patch contains missing values')
    lon=trans.c+trans.a*(np.arange(a.shape[1])+.5)
    lat=trans.f+trans.e*(np.arange(a.shape[0])+.5)
    np.savez_compressed(out/'terrain.npz',elevation=a,lat=lat,lon=lon,crs=str(crs))
    with rasterio.open(out/'terrain.tif','w',driver='GTiff',height=a.shape[0],width=a.shape[1],count=1,dtype='float32',crs=crs,transform=trans,nodata=np.nan,compress='deflate') as dst:
        dst.write(a,1)
    fig,ax=plt.subplots(figsize=(8,7)); im=ax.imshow(a,cmap='terrain',extent=[lon[0]-trans.a/2,lon[-1]+trans.a/2,lat[-1]+trans.e/2,lat[0]-trans.e/2]); fig.colorbar(im,ax=ax,label='Elevation (m)'); ax.set(title='ATLAS | Copernicus surface elevation',xlabel='Longitude (°)',ylabel='Latitude (°)'); fig.tight_layout(); fig.savefig(out/'terrain.png',dpi=160); plt.close(fig)
    return info


def vtec(path,out):
    d=read_ionex(path); a=d['vtec']; info=stats(a)
    np.savez_compressed(out/'vtec.npz',**d)
    i=len(a)//2
    fig,ax=plt.subplots(figsize=(11,5)); im=ax.pcolormesh(d['lon'],d['lat'],a[i],cmap='viridis',shading='nearest'); fig.colorbar(im,ax=ax,label='VTEC (TECU)'); ax.set(xlabel='Longitude (°)',ylabel='Latitude (°)',title=f"ATLAS | JPL global VTEC | {d['time_utc'][i]} UTC"); fig.tight_layout(); fig.savefig(out/'vtec.png',dpi=160); plt.close(fig)
    return {**info,'first_epoch':str(d['time_utc'][0]),'last_epoch':str(d['time_utc'][-1]),'shell_height_km':float(d['shell_height_km'])}


def stations(path,out):
    raw=json.loads(path.read_text()); rows=[]; skipped=0
    for sid,s in raw.items():
        try:
            lat,lon=float(s['Latitude']),float(s['Longitude'])
            if not (np.isfinite(lat) and np.isfinite(lon) and -90<=lat<=90 and -180<=lon<=360):
                raise ValueError('Invalid coordinates')
        except (KeyError,TypeError,ValueError):
            skipped+=1; continue
        rows.append((sid,lat,(lon+180)%360-180,s.get('LastData','')))
    if not rows:
        raise ValueError('No valid stations')
    rows.sort()
    with (out/'stations.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['station_id','latitude_deg','longitude_deg','last_data']); w.writerows(rows)
    fig,ax=plt.subplots(figsize=(11,5)); ax.scatter([r[2] for r in rows],[r[1] for r in rows],s=8,alpha=.6); ax.set(xlim=(-180,180),ylim=(-90,90),xlabel='Longitude (°)',ylabel='Latitude (°)',title='ATLAS | IGS station metadata snapshot'); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(out/'stations.png',dpi=160); plt.close(fig)
    return {'stations':len(rows),'skipped':skipped,'note':'Current metadata, not verified historical station availability.'}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--domain',choices=['all',*SOURCES],default='all'); p.add_argument('--data-dir',type=Path,default=Path('data/raw')); p.add_argument('--out-dir',type=Path,default=Path('out')); p.add_argument('--offline',action='store_true',help='Use manually downloaded files only'); args=p.parse_args(); args.out_dir.mkdir(parents=True,exist_ok=True)
    domains=list(SOURCES) if args.domain=='all' else [args.domain]
    funcs={'terrain':terrain,'vtec':vtec,'stations':stations}
    for d in domains:
        path=args.data_dir/FILES[d]; print(f'Preparing {d}...',flush=True)
        if not args.offline: download(SOURCES[d],path)
        if not path.is_file(): raise FileNotFoundError(path)
        result=funcs[d](path,args.out_dir); result['source']=SOURCES[d]; result['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        (args.out_dir/f'{d}_metadata.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__': main()
