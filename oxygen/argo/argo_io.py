"""Read adjusted Argo profiles and convert the tab-separated compilation by year."""

from pathlib import Path
from tempfile import TemporaryDirectory

import dask.dataframe as dd
import pandas as pd

from oxygen.core.config import _PATHS_CFG, argo_path, tmp_parquet_path


def process_argo_txt_to_yearly_parquet_dask(origin_dir=None, temp_dir=None, final_dir=None):
    """Number WMO/cycle pairs across the entire snapshot before splitting it into years."""
    source = Path(origin_dir or _PATHS_CFG['paths']['argo_txt_input'])
    destination = Path(final_dir or argo_path)
    files = sorted(source.glob('*.txt'))
    if not files:
        raise FileNotFoundError(f'No Argo text files in {source}')
    raw = dd.read_csv([str(f) for f in files], sep='\t', na_values=[-999], assume_missing=True,
                      blocksize=None).rename(columns={'WMO': 'Platform_number', 'Lon': 'Longitude',
                                                     'Lat': 'Latitude'})
    keys = ['Platform_number', 'Cycle']
    index = raw[keys].drop_duplicates().compute().sort_values(keys)
    index['Profile_number'] = range(1, len(index) + 1)
    raw = raw.merge(index, on=keys, how='left').drop(columns='Cycle')
    types = {field: 'float32' for field in raw.select_dtypes(include='float64').columns}
    types.update(Year='Int16', Month='Int8', Day='Int8', Platform_number='Int64', Profile_number='Int64')
    raw = raw.dropna(subset=['Year']).astype(types)
    destination.mkdir(parents=True, exist_ok=True)
    work = Path(temp_dir or tmp_parquet_path)
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work) as temp:
        root = Path(temp) / 'annual'
        raw.to_parquet(root, write_index=False, partition_on=['Year'])
        for folder in sorted(root.glob('Year=*')):
            year = int(folder.name.split('=')[1])
            frame = pd.read_parquet(folder)
            frame['Year'] = year
            frame.sort_values(['Month', 'Day', 'Platform_number'], kind='stable', inplace=True)
            frame.to_parquet(destination / f'Argo{year}.parquet', index=False)


def load_argo_data(year, data_dir=None, *, profile_ids=None):
    """Read the adjusted measurements and their separate quality flags for one year."""
    path = Path(data_dir or argo_path) / f'Argo{year}.parquet'
    filters = None if profile_ids is None else [('Profile_number', 'in', sorted(map(int, profile_ids)))]
    data = pd.read_parquet(path, filters=filters)
    names = {'Temp_Adjusted': 'Temperature', 'PSAL_Adjusted': 'Salinity',
             'DOXY_Adjusted': 'DO', 'Temp_Adjusted_Flag': 'Temperature_Flag',
             'PSAL_Adjusted_Flag': 'Salinity_Flag', 'DOXY_Adjusted_Flag': 'DO_Flag'}
    columns = ['Year', 'Month', 'Day', 'Longitude', 'Latitude', 'Depth', 'Profile_number',
               'Platform_number', 'Temperature', 'DO', 'Salinity',
               'Temperature_Flag', 'DO_Flag', 'Salinity_Flag']
    return data.rename(columns=names)[columns]
