#!/bin/bash --login
# Entry point of the Docker image: run hyp3_snow in its environment with the container's arguments
set -e
conda activate hyp3-snow
exec python -um hyp3_snow "$@"
