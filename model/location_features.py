"""Location input choices and the archived Toronto polygon/Census join.

The geometry algorithm and Census row definitions are adapted from this project's
compare_location.py. Geometry uses matplotlib.path.Path, not GeoPandas.
"""
import json
import numpy as np
import pandas as pd
from matplotlib.path import Path as Ring

BASE_NUM = ['estimated_area_sqft', 'bedrooms', 'bathrooms', 'list_year', 'list_month']
BASE_CAT = ['home_type']
COORDS = ['latitude', 'longitude']
VARIANTS = {
    'no_location': (BASE_NUM, BASE_CAT),
    'coordinates': (BASE_NUM + COORDS, BASE_CAT),
    'listing': (BASE_NUM, BASE_CAT + ['neighbourhood']),
    'coords_listing': (BASE_NUM + COORDS, BASE_CAT + ['neighbourhood']),
    'coords_listing_official': (BASE_NUM + COORDS,
                                BASE_CAT + ['neighbourhood', 'official_neighbourhood']),
    'coords_listing_census': (BASE_NUM + COORDS + ['household_income', 'apartment_share'],
                              BASE_CAT + ['neighbourhood']),
}


def match_neighbourhoods(homes, features):
    """Assign only an unambiguous polygon match; flag edges/outside/missing points."""
    xy = homes[['longitude', 'latitude']].to_numpy(float)
    matches = np.zeros(len(homes), dtype=int)
    edge = np.zeros(len(homes), dtype=bool)
    codes = np.zeros(len(homes), dtype=int)
    for feature in features:
        geom = feature['geometry']
        if geom['type'] not in ('Polygon', 'MultiPolygon'):
            raise ValueError('Expected Polygon or MultiPolygon geometry')
        polygons = geom['coordinates'] if geom['type'] == 'MultiPolygon' else [geom['coordinates']]
        inside = np.zeros(len(homes), dtype=bool)
        for polygon in polygons:
            part = np.ones(len(homes), dtype=bool)
            for i, ring in enumerate(polygon):
                path = Ring(np.asarray(ring))
                a = path.contains_points(xy, radius=1e-9)
                b = path.contains_points(xy, radius=-1e-9)
                edge |= a != b
                part &= (a & b) if i == 0 else ~(a | b)
            inside |= part
        matches += inside
        codes[inside] = int(feature['properties']['AREA_SHORT_CODE'])
    out = homes[['property_id', 'longitude', 'latitude']].copy()
    out['status'] = np.select(
        [~np.isfinite(xy).all(axis=1), edge | (matches > 1), matches == 0],
        ['missing coordinates', 'ambiguous boundary', 'outside polygons'], default='matched')
    out['official_id'] = pd.array(np.where(out.status.eq('matched'), codes, np.nan), dtype='Int64')
    names = {int(f['properties']['AREA_SHORT_CODE']): f['properties']['AREA_NAME'] for f in features}
    out['official_neighbourhood'] = out.official_id.map(names)
    return out


def read_census(path):
    profile = pd.read_excel(path, sheet_name=0, header=None)
    labels = profile.iloc[:, 0].astype(str).str.strip()

    def row(label):
        selected = profile.loc[labels.eq(label)]
        if len(selected) != 1:
            raise ValueError(f'Expected one Census row for {label!r}')
        return pd.to_numeric(selected.iloc[0, 1:], errors='raise').to_numpy(float)

    income = row('Median total income of household in 2020 ($)')
    total = row('Total - Occupied private dwellings by structural type of dwelling - 25% sample data')
    apartment = sum(row(label) for label in [
        'Apartment or flat in a duplex',
        'Apartment in a building that has fewer than five storeys',
        'Apartment in a building that has five or more storeys'])
    if (total <= 0).any():
        raise ValueError('Invalid Census denominator')
    share = apartment / total
    # Published rounded counts in neighbourhood 170 give about 1.00067.
    # Preserve the earlier study's explicit cap, but reject substantial excess.
    if not np.isfinite(share).all() or (share < 0).any() or (share >= 1.001).any():
        raise ValueError('Unexpected apartment share; inspect the source workbook')
    stats = pd.DataFrame({'official_id': row('Neighbourhood Number').astype(int),
                          'household_income': income, 'apartment_share': share.clip(max=1)})
    if len(stats) != 158 or not stats.official_id.is_unique:
        raise ValueError('Expected 158 unique Census neighbourhoods')
    return stats


def add_location_features(homes, data_dir):
    features = json.loads((data_dir / 'boundary.geojson').read_text(encoding='utf-8'))['features']
    stats = read_census(data_dir / 'profile.xlsx')
    if len(features) != 158 or set(stats.official_id) != {
            int(f['properties']['AREA_SHORT_CODE']) for f in features}:
        raise ValueError('Boundary and Census area codes do not match')
    matched = match_neighbourhoods(homes, features).merge(stats, on='official_id', how='left',
                                                          validate='many_to_one', sort=False)
    # The archived 5,024 rows all matched. Do not silently change the sample.
    if not matched.status.eq('matched').all() or matched[['household_income', 'apartment_share']].isna().any().any():
        raise ValueError('Incomplete geographic/Census match; inspect inputs before comparing models')
    enriched = homes.merge(matched[['property_id', 'official_neighbourhood', 'household_income',
                                    'apartment_share']], on='property_id', how='left',
                           validate='one_to_one', sort=False)
    return enriched, matched
