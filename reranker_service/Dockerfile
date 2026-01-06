ARG TRITON_IMAGE=nvcr.io/nvidia/tritonserver:23.10-py3
FROM ${TRITON_IMAGE}

ENV TRANSFORMERS_CACHE=/opt/triton/models/cache
RUN mkdir -p /opt/triton/models/cache

COPY reranker_service/requirements.txt /opt/triton/requirements.txt
RUN pip install --no-cache-dir -r /opt/triton/requirements.txt

COPY triton_model_repository /models

CMD ["tritonserver", "--model-repository=/models", "--allow-metrics=true"]
