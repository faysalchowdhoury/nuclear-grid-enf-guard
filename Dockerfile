# Reproducible CPU environment for nuclear-grid-enf-guard.
#   docker build -t enf-guard .
#   docker run --rm -v "$PWD:/work" enf-guard bash scripts/run_all.sh
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libsndfile1 fonts-liberation \
        texlive-latex-base texlive-latex-recommended texlive-latex-extra \
        texlive-fonts-recommended texlive-publishers texlive-science latexmk \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work
COPY pyproject.toml README.md ./
COPY data_pipeline data_pipeline
COPY models models
COPY theory theory
COPY experiments experiments
COPY figures figures
COPY tests tests
COPY scripts scripts
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -e ".[test]"

CMD ["bash", "scripts/run_all.sh"]
