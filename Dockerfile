# Non-privileged isolated container for Project Genesis
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SDL_VIDEODRIVER=dummy

# Run as non-root user
RUN useradd --create-home --shell /bin/bash genesis
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY genesis/ ./genesis/
COPY tests/ ./tests/
COPY main.py pyproject.toml ./

RUN chown -R genesis:genesis /app
USER genesis

# Default to headless RL training; override for pytest or custom timesteps
CMD ["python", "main.py", "--headless", "--timesteps", "1000", "--seed", "42"]
