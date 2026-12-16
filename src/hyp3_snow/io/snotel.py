"""Find SNOTEL stations and download their hourly data from the NRCS AWDB web service."""

import pandas as pd
from shapely.geometry import Point

from hyp3_snow.constants import AWDB_URL, METERS_PER_FOOT, METERS_PER_INCH
from hyp3_snow.io.fetch import fetch_json


def search_snotel(geometry):
    """Find the SNOTEL stations inside a shapely geometry given in longitude and latitude.

    Returns one row per station: id, name, state, longitude, latitude [degrees] and elevation [meters].
    """
    # The service has no spatial search, so list every SNOTEL station and keep the ones inside
    all_stations = fetch_json(f'{AWDB_URL}/stations', {'stationTriplets': '*:*:SNTL'})
    stations = pd.DataFrame(
        {
            'id': station['stationId'],
            'name': station['name'],
            'state': station['stateCode'],
            'longitude': station['longitude'],
            'latitude': station['latitude'],
            'elevation': station['elevation'] * METERS_PER_FOOT,
        }
        for station in all_stations
    )
    inside = [geometry.contains(Point(lon, lat)) for lon, lat in zip(stations.longitude, stations.latitude)]
    return stations[inside].reset_index(drop=True)


def download_snotel(snotel_id, start_date, end_date):
    """Download hourly SWE and snow depth [meters] for one SNOTEL station id, such as 637, indexed by UTC time.

    Dates are YYYY-MM-DD in the station's local standard time, which is what the service takes.
    """
    triplet = {'stationTriplets': f'{snotel_id}:*:SNTL'}
    params = triplet | {'elements': 'WTEQ,SNWD', 'duration': 'HOURLY', 'beginDate': start_date, 'endDate': end_date}
    stations = fetch_json(f'{AWDB_URL}/data', params)
    if len(stations) != 1:
        raise ValueError(f'Expected one SNOTEL station for id {snotel_id}, found {len(stations)}')

    # One column per element, converted from inches to meters as it is read
    names = {'WTEQ': 'swe', 'SNWD': 'snow_depth'}
    columns = {}
    for element in stations[0]['data']:
        if element['stationElement']['storedUnitCode'] != 'in':
            raise ValueError(f'SNOTEL {element["stationElement"]["elementCode"]} is not stored in inches')
        values = pd.Series({value['date']: value.get('value') for value in element['values']}, dtype=float)
        columns[names[element['stationElement']['elementCode']]] = values * METERS_PER_INCH
    data = pd.DataFrame(columns)

    # The station reports in its local standard time all year; shift that to UTC
    utc_offset = pd.Timedelta(hours=fetch_json(f'{AWDB_URL}/stations', triplet)[0]['dataTimeZone'])
    data.index = (pd.to_datetime(data.index) - utc_offset).tz_localize('UTC').rename('time')

    if data.max().max() > 15:
        raise ValueError('SNOTEL SWE or snow depth is not plausible in meters')
    return data.sort_index()
