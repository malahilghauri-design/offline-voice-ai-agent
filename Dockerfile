FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN apt-get update && apt-get install -y --no-install-recommends espeak-ng && rm -rf /var/lib/apt/lists/*
COPY . .
# Voices are excluded from the image by .dockerignore (about 123 MB).
# Download them into voices/ or mount them at run time before speaking,
# and give the container about 2 GB of free memory: this CMD runs the
# full LLM turn, which has not been run on a low-memory machine.
CMD ["python", "-m", "scripts.talk", "--text", "Hello, how are you?", "--lang", "en"]
