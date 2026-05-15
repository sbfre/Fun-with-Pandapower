# pandapower Docker + Dev Container Project

This project gives you a ready-to-use development environment for pandapower using Docker and VS Code Dev Containers.

## Prerequisites

- Docker Desktop (running)
- VS Code
- VS Code extension: Dev Containers

## Open In Dev Container

1. Open this folder in VS Code.
2. Run command: `Dev Containers: Reopen in Container`.
3. Wait until the container build finishes.

## Run The Example

Inside the container terminal:

```bash
python src/main.py
```

You should see power flow results from a small transformer + load network.

## Project Structure

- `.devcontainer/devcontainer.json`: Dev Container configuration
- `.devcontainer/Dockerfile`: Python image with pandapower dependencies
- `docker-compose.yml`: Container service definition
- `requirements.txt`: Python dependencies
- `src/main.py`: Starter pandapower script
