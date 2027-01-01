# VinoDeck model converter: Hugging Face / local / GGUF -> OpenVINO IR.
# Run as a one-shot container from the VinoDeck Converter page:
#   docker run --rm --user UID:GID -v job:/job -v staging:/output -v cache:/cache \
#       -v input:/input:ro,z ghcr.io/black-core-sec/vinodeck-converter:<version>
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/hf \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1 \
    HOME=/tmp

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY containers/converter/requirements.txt /tmp/requirements.txt
# Resolve CPU-only PyTorch from the PyTorch index and everything else from PyPI.
RUN pip install \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

COPY containers/converter/vinodeck_convert.py /opt/vinodeck/convert.py
RUN chmod 0755 /opt/vinodeck/convert.py && mkdir -p /job /output /cache

ENTRYPOINT ["python", "/opt/vinodeck/convert.py"]
CMD ["/job/request.json"]
