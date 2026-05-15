FROM mcr.microsoft.com/devcontainers/python:1-3.11-bullseye

WORKDIR /workspace

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
