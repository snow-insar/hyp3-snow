FROM condaforge/mambaforge:latest

# For opencontainers label definitions, see:
#    https://github.com/opencontainers/image-spec/blob/master/annotations.md
LABEL org.opencontainers.image.title="HyP3 snow"
LABEL org.opencontainers.image.description="HyP3 plugin that estimates snow water equivalent from NISAR interferograms."
LABEL org.opencontainers.image.licenses="BSD-3-Clause"
LABEL org.opencontainers.image.url="https://github.com/snow-insar/hyp3-snow"
# No org.opencontainers.image.source label: GitHub would tie the image to the repo it names, and the image is
# pushed by the private repo's workflow, which may only write images tied to its own repo
LABEL org.opencontainers.image.documentation="https://hyp3-docs.asf.alaska.edu"

# Dynamic labels to define at build time via `docker build --label`
# LABEL org.opencontainers.image.created=""
# LABEL org.opencontainers.image.version=""
# LABEL org.opencontainers.image.revision=""

ARG DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=true

RUN apt-get update && apt-get install -y --no-install-recommends unzip vim && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

ARG CONDA_UID=1000
ARG CONDA_GID=1000

# A non-root user that owns the conda install and starts in the base environment
RUN groupadd -g "${CONDA_GID}" --system conda && \
    useradd -l -u "${CONDA_UID}" -g "${CONDA_GID}" --system -d /home/conda -m  -s /bin/bash conda && \
    chown -R conda:conda /opt && \
    echo ". /opt/conda/etc/profile.d/conda.sh" >> /home/conda/.profile && \
    echo "conda activate base" >> /home/conda/.profile

USER ${CONDA_UID}
SHELL ["/bin/bash", "-l", "-c"]
WORKDIR /home/conda/

COPY --chown=${CONDA_UID}:${CONDA_GID} . /hyp3-snow/

# Create the hyp3-snow environment, make it the one a login shell starts in, and install the package into it.
# --no-deps: the environment already holds every dependency, and without it pip tries to compile gdal from
# source, because hyp3lib asks for an older gdal than conda-forge installs
RUN mamba env create -f /hyp3-snow/environment.yml && \
    conda clean -afy && \
    conda activate hyp3-snow && \
    sed -i 's/conda activate base/conda activate hyp3-snow/g' /home/conda/.profile && \
    python -m pip install --no-deps --no-cache-dir /hyp3-snow

ENTRYPOINT ["/hyp3-snow/src/hyp3_snow/etc/entrypoint.sh"]
CMD ["-h"]
