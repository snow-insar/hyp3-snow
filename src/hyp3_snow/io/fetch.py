"""Fetch data over the network, trying again when a request fails."""

import logging
import time
import urllib.request
from pathlib import Path

import requests

from hyp3_snow.constants import FETCH_TRIES, FETCH_WAIT

log = logging.getLogger(__name__)


def retry(function, *args, **kwargs):
    """Call `function` with the given arguments, again after a wait each time it raises, up to FETCH_TRIES times."""
    for attempt in range(1, FETCH_TRIES + 1):
        try:
            return function(*args, **kwargs)
        except Exception as error:
            # The last failure is passed on as it is
            if attempt == FETCH_TRIES:
                raise
            log.warning('%s failed (%s), try %d of %d follows', function.__name__, error, attempt + 1, FETCH_TRIES)
            time.sleep(FETCH_WAIT)


def _get_json(url, params):
    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()
    return response.json()


def fetch_json(url, params=None):
    """Get the JSON answer of a web service at an http(s) `url` with query `params`."""
    return retry(_get_json, url, params)


def fetch_file(url, out_path):
    """Download the file at an http(s) or ftp `url` to `out_path`, unless it is already there. Returns the path."""
    out_path = Path(out_path)
    if not out_path.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Download to a .part file first so an interrupted file is never kept
        part = out_path.with_suffix('.part')
        retry(urllib.request.urlretrieve, url, part)
        part.rename(out_path)
    return out_path
