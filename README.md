# OptiBot Mini-Clone

Daily ingestion job that pulls OptiSigns Zendesk Help Center articles, converts them to Markdown, uploads changed documents to an OpenAI Vector Store, and creates or updates an OpenAI Assistant connected with `file_search`.

## Setup

```bash
cp .env.sample .env
```

Set `OPENAI_API_KEY` in `.env`. Optional values: `OPENAI_VECTOR_STORE_NAME`, `OPENAI_ASSISTANT_NAME`, `ZENDESK_ARTICLES_URL`, and `MIN_ARTICLES`.

## Run Locally

```bash
python -m venv .venv
# PowerShell
.\.venv\Scripts\Activate.ps1

# Command Prompt
.\.venv\Scripts\activate.bat

pip install -r requirements.txt
python main.py
```

The job writes Markdown files to `articles/`, tracks MD5 deltas in `scrape_state.json`, logs `Added`, `Updated`, and `Skipped`, uploads only changed `.md` files, then exits.

## Run With Docker

```bash
docker build -t optibot-job .
docker run --rm --env-file .env optibot-job
```

For a daily job, run this image from cron, DigitalOcean Jobs, Railway Cron, Render Cron Jobs, Fly Machines, AWS ECS Scheduled Tasks, or another scheduler. The container runs once and exits with code `0` on success.

## Chunking Strategy

The script uploads complete Markdown article files to OpenAI Vector Store through `client.beta.vector_stores.file_batches.upload_and_poll`. OpenAI's Vector Store and `file_search` tool automatically handle optimal chunking, embedding, indexing, and retrieval, so the ingestion code preserves each article as a clean source document instead of manually splitting text.
