import gzip
import json
import numpy as np
import rasterio
from rasterio.transform import from_origin
from atlas.ionex import read_ionex
from atlas.data_preparation import stations, terrain


def record(value,label): return f'{value:<60}{label}\n'


def test_ionex(tmp_path):
    p=tmp_path/'sample.INX.gz'
    lines=[record('    -1','EXPONENT'),record('','END OF HEADER'),record('1','START OF TEC MAP'),record('2024 1 1 0 0 0','EPOCH OF CURRENT MAP')]
    for lat in [5,-5]:
        lines.append(record('  '+''.join(f'{x:6.1f}' for x in [lat,-180,180,180,450]),'LAT/LON1/LON2/DLON/H'))
        lines.append(''.join(f'{x:5d}' for x in [123,9999,123])+'\n')
    lines.append(record('1','END OF TEC MAP'))
    with gzip.open(p,'wt') as f: f.writelines(lines)
    d=read_ionex(p); assert d['vtec'].shape==(1,2,2); assert np.allclose(d['lat'],[-5,5]); assert np.isclose(d['vtec'][0,0,0],12.3); assert np.isnan(d['vtec'][0,0,1])


def test_stations(tmp_path):
    p=tmp_path/'stations.json'; p.write_text(json.dumps({'A':{'Latitude':'16.2','Longitude':'-61.5'},'B':{'Latitude':'bad'}})); r=stations(p,tmp_path); assert r['stations']==1 and r['skipped']==1


def test_terrain(tmp_path):
    p=tmp_path/'fake.tif'; a=np.ones((3600,3600),dtype=np.float32)*100
    with rasterio.open(p,'w',driver='GTiff',height=3600,width=3600,count=1,dtype='float32',crs='EPSG:4326',transform=from_origin(88,28,1/3600,1/3600)) as dst: dst.write(a,1)
    r=terrain(p,tmp_path); assert r['shape']==[512,512] and r['mean']==100
