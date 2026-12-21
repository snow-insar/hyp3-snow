"""Snow processing for HyP3."""
import logging
import os
import sys
import warnings
from argparse import ArgumentParser
from importlib.metadata import entry_points
from pathlib import Path

from hyp3lib.fetch import write_credentials_to_netrc_file


def main():
    """HyP3 entry point for hyp3_snow: hand over to the process named by ++process."""
    # '+' prefix so the process's own '-' and '--' arguments, -h included, pass through untouched
    parser = ArgumentParser(prefix_chars="+", add_help=False)
    parser.add_argument("++process", choices=["nearest_neighbor_swe_retrieval", "modeling"], default="nearest_neighbor_swe_retrieval")
    args, unknowns = parser.parse_known_args()

    # The NISAR DEM and the GUNW download both log in to Earthdata through ~/.netrc
    username, password = os.getenv("EARTHDATA_USERNAME"), os.getenv("EARTHDATA_PASSWORD")
    if username and password:
        write_credentials_to_netrc_file(username, password, append=False)
    if not (Path.home() / ".netrc").exists():
        warnings.warn("Earthdata credentials must be present as environment variables, or in your netrc.", UserWarning)

    logging.basicConfig(format="%(asctime)s - %(levelname)s - %(message)s", datefmt="%m/%d/%Y %I:%M:%S %p", level=logging.INFO)

    (process,) = entry_points(group="hyp3", name=args.process)
    sys.argv = [args.process, *unknowns]
    process.load()()


if __name__ == "__main__":
    main()
