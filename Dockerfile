FROM python:3.11-slim

WORKDIR /app

# Install dependencies first, in their own layer, so source-code changes
# below don't force a full dependency reinstall on every build.
#
# The trailing "-e ." in requirements.txt (editable install of this
# project) is skipped here: it needs the full source tree already present,
# which would defeat this caching step. It isn't needed to run the app -
# gunicorn/python resolve `src.Airbnb...` imports via the working directory
# already being on sys.path.
COPY requirements.txt ./
RUN grep -vxF -- '-e .' requirements.txt > requirements-docker.txt \
    && pip install --no-cache-dir -r requirements-docker.txt \
    && rm requirements-docker.txt

# Copy only what's required to serve predictions - source, templates,
# static assets, and the trained model/preprocessor artifacts. The large
# training CSVs are excluded via .dockerignore.
COPY app.py ./
COPY src ./src
COPY templates ./templates
COPY static ./static
COPY Artifacts/Model.pkl Artifacts/Preprocessor.pkl ./Artifacts/

# Configurable at `docker run` time via -e PORT=..., defaults to 8080 to
# match the local (python app.py) development entry point.
ENV PORT=8080
EXPOSE 8080

# Production serving uses gunicorn, not the Flask development server.
# `exec` replaces the shell with the gunicorn process (PID 1) so it receives
# SIGTERM directly from `docker stop` instead of it being swallowed by /bin/sh,
# while still allowing ${PORT} to be expanded at container start time.
CMD exec gunicorn --bind 0.0.0.0:${PORT} app:app
