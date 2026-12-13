"""Read standard gridded, single-shell IONEX TEC maps (including gzip)."""
from pathlib import Path
from datetime import datetime
import gzip
import numpy as np


def read_ionex(path):
    path = Path(path)
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='ascii', errors='strict') as f:
        lines = iter(f)
        exponent = None
        for line in lines:
            label = line[60:].strip()
            if label == 'EXPONENT':
                exponent = int(line[:60].split()[0])
            elif label == 'END OF HEADER':
                break
        else:
            raise ValueError('IONEX header not terminated')
        if exponent is None:
            raise ValueError('IONEX exponent missing')
        maps, epochs = [], []
        rows = None
        grid = None
        for line in lines:
            label = line[60:].strip()
            if label == 'START OF TEC MAP':
                if rows is not None:
                    raise ValueError('Nested TEC map')
                rows, epoch, height = [], None, None
            elif rows is not None and label == 'EPOCH OF CURRENT MAP':
                epoch = datetime(*map(int, line[:60].split()[:6]))
            elif rows is not None and label == 'LAT/LON1/LON2/DLON/H':
                # IONEX defines five F6.1 fields after two spaces.
                lat, lon1, lon2, step, h = [float(line[i:i+6]) for i in range(2,32,6)]
                if step == 0:
                    raise ValueError('Unsupported zero longitude spacing')
                n = int(round((lon2-lon1)/step)) + 1
                if n <= 0 or not np.isclose(lon1+(n-1)*step, lon2):
                    raise ValueError('Invalid longitude grid')
                lons = lon1 + np.arange(n)*step
                if height is not None and not np.isclose(height,h):
                    raise ValueError('Multiple shell heights not supported')
                height = h
                values = []
                while len(values) < n:
                    raw = next(lines).rstrip('\r\n')
                    # Data records use fixed-width I5 fields, not labels.
                    values.extend(int(raw[i:i+5]) for i in range(0,len(raw),5) if raw[i:i+5].strip())
                if len(values) != n:
                    raise ValueError('Unexpected TEC row length')
                vals = np.asarray(values, dtype=np.float64)
                vals[vals == 9999] = np.nan
                rows.append((lat,lons,vals*10.0**exponent))
            elif rows is not None and label == 'END OF TEC MAP':
                if not rows or epoch is None:
                    raise ValueError('Incomplete TEC map')
                lat = np.array([r[0] for r in rows]); lon = rows[0][1]
                if len(np.unique(lat)) != len(lat) or any(not np.array_equal(r[1],lon) for r in rows):
                    raise ValueError('Inconsistent grid')
                if grid is None:
                    grid = (lat,lon,height)
                elif not (np.array_equal(lat,grid[0]) and np.array_equal(lon,grid[1]) and np.isclose(height,grid[2])):
                    raise ValueError('Grid changes between maps')
                maps.append(np.stack([r[2] for r in rows])); epochs.append(epoch.isoformat())
                rows = None
        if rows is not None or not maps:
            raise ValueError('Missing or unterminated TEC maps')
    lat,lon,height = grid
    # Sort axes; remove the duplicate periodic endpoint if present.
    li, lj = np.argsort(lat), np.argsort(lon)
    lat,lon = lat[li],lon[lj]
    tec = np.stack(maps).astype(np.float32)[:,li,:][:,:,lj]
    if len(lon)>1 and np.isclose(lon[-1]-lon[0],360):
        lon,tec = lon[:-1],tec[:,:,:-1]
    return {'lat':lat,'lon':lon,'vtec':tec,'time_utc':np.array(epochs),'shell_height_km':np.array(height)}
