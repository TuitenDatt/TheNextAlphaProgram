import hashlib
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from markdownify import markdownify as md
from openai import OpenAI


ARTICLES_DIR = Path("articles")
STATE_FILE = Path("scrape_state.json")
DEFAULT_ARTICLES_URL = "https://support.optisigns.com/api/v2/help_center/en-us/articles.json"
DEFAULT_VECTOR_STORE_NAME = "OptiBot_Store"
DEFAULT_ASSISTANT_NAME = "OptiBot_Assistant"
SYSTEM_PROMPT = (
    "You are OptiBot, the customer-support bot for OptiSigns.com.\n"
    "\u2022 Tone: helpful, factual, concise.\n"
    "\u2022 Only answer using the uploaded docs.\n"
    "\u2022 Max 5 bullet points; else link to the doc.\n"
    "\u2022 Cite up to 3 'Article URL:' lines per reply."
)


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%SZ",
)
logger = logging.getLogger("optibot-ingest")


def slugify(value: str) -> str:
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = re.sub(r"-{2,}", "-", value).strip("-")
    return value[:80] or "article"


def content_md5(content: str) -> str:
    return hashlib.md5(content.encode("utf-8")).hexdigest()


def load_state() -> dict[str, Any]:
    if not STATE_FILE.exists():
        return {"articles": {}}
    try:
        with STATE_FILE.open("r", encoding="utf-8") as f:
            state = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Could not read %s: %s. Starting with empty state.", STATE_FILE, exc)
        return {"articles": {}}
    state.setdefault("articles", {})
    return state


def save_state(state: dict[str, Any]) -> None:
    tmp_path = STATE_FILE.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
        f.write("\n")
    tmp_path.replace(STATE_FILE)


def fetch_articles(api_url: str, minimum: int) -> list[dict[str, Any]]:
    articles: list[dict[str, Any]] = []
    next_url: str | None = api_url
    session = requests.Session()
    session.headers.update(
        {
            "Accept": "application/json",
            "User-Agent": "optibot-mini-clone/1.0",
        }
    )

    while next_url:
        logger.info("Fetching Zendesk articles page: %s", next_url)
        response = session.get(next_url, params={"per_page": 100}, timeout=30)
        response.raise_for_status()
        payload = response.json()
        page_articles = payload.get("articles", [])
        articles.extend(page_articles)
        next_url = payload.get("next_page")
        if not page_articles:
            break

    if len(articles) < minimum:
        logger.warning("Fetched %s articles, below requested minimum %s.", len(articles), minimum)
    else:
        logger.info("Fetched %s articles.", len(articles))
    return articles


def article_to_markdown(article: dict[str, Any]) -> tuple[Path, str]:
    article_id = str(article["id"])
    title = article.get("title") or f"Article {article_id}"
    html_url = article.get("html_url") or ""
    body = article.get("body") or ""
    slug = slugify(title)
    path = ARTICLES_DIR / f"{article_id}-{slug}.md"
    markdown_body = md(
        body,
        heading_style="ATX",
        bullets="-",
        strip=["script", "style"],
    ).strip()
    content = f"Article URL: {html_url}\n\n# {title}\n\n{markdown_body}\n"
    return path, content


def write_markdown_files(
    articles: list[dict[str, Any]],
    state: dict[str, Any],
) -> tuple[list[Path], dict[str, int]]:
    ARTICLES_DIR.mkdir(parents=True, exist_ok=True)
    changed_files: list[Path] = []
    counts = {"added": 0, "updated": 0, "skipped": 0}
    state_articles = state.setdefault("articles", {})

    for article in articles:
        path, content = article_to_markdown(article)
        article_id = str(article["id"])
        digest = content_md5(content)
        previous = state_articles.get(article_id)
        existing_hash = previous.get("md5") if isinstance(previous, dict) else previous

        if existing_hash == digest and path.exists():
            counts["skipped"] += 1
            continue

        status = "updated" if existing_hash else "added"
        path.write_text(content, encoding="utf-8", newline="\n")
        state_articles[article_id] = {
            "md5": digest,
            "path": path.as_posix(),
            "title": article.get("title") or "",
            "html_url": article.get("html_url") or "",
        }
        changed_files.append(path)
        counts[status] += 1

    return changed_files, counts


def find_or_create_vector_store(client: OpenAI, name: str) -> Any:
    vector_stores_api = getattr(client, "vector_stores", None) or client.beta.vector_stores

    for store in vector_stores_api.list(limit=100).data:
        if store.name == name:
            logger.info("Using existing vector store: %s (%s)", name, store.id)
            return store
    store = vector_stores_api.create(name=name)
    logger.info("Created vector store: %s (%s)", name, store.id)
    return store


def find_or_create_assistant(client: OpenAI, name: str, vector_store_id: str) -> Any:
    assistant = None
    for item in client.beta.assistants.list(limit=100).data:
        if item.name == name:
            assistant = item
            break

    assistant_payload = {
        "name": name,
        "instructions": SYSTEM_PROMPT,
        "model": "gpt-4o-mini",
        "tools": [{"type": "file_search"}],
        "tool_resources": {"file_search": {"vector_store_ids": [vector_store_id]}},
    }

    if assistant:
        updated = client.beta.assistants.update(assistant.id, **assistant_payload)
        logger.info("Updated assistant: %s (%s)", name, updated.id)
        return updated

    created = client.beta.assistants.create(**assistant_payload)
    logger.info("Created assistant: %s (%s)", name, created.id)
    return created


def upload_changed_files(client: OpenAI, vector_store_id: str, files: list[Path]) -> None:
    if not files:
        logger.info("No new or updated markdown files to upload.")
        return

    vector_stores_api = getattr(client, "vector_stores", None) or client.beta.vector_stores
    streams = []
    try:
        for path in files:
            streams.append(path.open("rb"))
        logger.info("Uploading %s changed file(s) to vector store %s.", len(streams), vector_store_id)
        batch = vector_stores_api.file_batches.upload_and_poll(
            vector_store_id=vector_store_id,
            files=streams,
        )
        logger.info(
            "Upload batch complete: id=%s status=%s file_counts=%s",
            batch.id,
            batch.status,
            batch.file_counts,
        )
        if batch.status != "completed":
            raise RuntimeError(f"Vector store upload batch ended with status={batch.status}")
    finally:
        for stream in streams:
            stream.close()


def main() -> int:
    load_dotenv()

    if not os.getenv("OPENAI_API_KEY"):
        logger.error("OPENAI_API_KEY is required. Set it in .env or the container environment.")
        return 1

    api_url = os.getenv("ZENDESK_ARTICLES_URL", DEFAULT_ARTICLES_URL)
    minimum = int(os.getenv("MIN_ARTICLES", "30"))
    vector_store_name = os.getenv("OPENAI_VECTOR_STORE_NAME", DEFAULT_VECTOR_STORE_NAME)
    assistant_name = os.getenv("OPENAI_ASSISTANT_NAME", DEFAULT_ASSISTANT_NAME)

    state = load_state()
    articles = fetch_articles(api_url, minimum)
    changed_files, counts = write_markdown_files(articles, state)

    client = OpenAI()
    vector_store = find_or_create_vector_store(client, vector_store_name)
    upload_changed_files(client, vector_store.id, changed_files)
    assistant = find_or_create_assistant(client, assistant_name, vector_store.id)

    state["vector_store"] = {"id": vector_store.id, "name": vector_store.name}
    state["assistant"] = {"id": assistant.id, "name": assistant.name}
    save_state(state)

    logger.info(
        "Article delta summary: Added=%s Updated=%s Skipped=%s",
        counts["added"],
        counts["updated"],
        counts["skipped"],
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        logger.exception("Ingestion job failed.")
        raise SystemExit(1)
