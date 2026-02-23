# solve-sf-vpr

SF311 image embedding ingest + nearest-neighbor search.

## Project Layout


```text
solve-sf-vpr/
├── main.py                    # CLI entrypoint (keep using: uv run python main.py ...)
├── sf311_vpr/
│   ├── embeddings.py          # embedding model + batch inference
│   ├── fetch_sf311.py         # SF311/Open311 fetch + media URL resolution
│   ├── pipeline.py            # ingest orchestration
│   ├── storage_sqlite.py      # sqlite persistence + KNN queries
│   ├── time_windows.py        # --last-days/--last-hours/start-end handling
│   ├── web_app.py             # Flask debug UI
│   ├── templates/
│   └── static/
├── tests/
└── data/
```

## Common Commands

Ingest recent data:

```bash
uv run python main.py ingest --last-hours 3
```

Run nearest-neighbor query for an existing request id:

```bash
uv run python main.py neighbors --service-request-id 101003529420 --limit 10 --metric cosine
```
Run web app:

```bash
uv run python main.py web
```

## Notes

- DB default path: `data/sf311_embeddings.sqlite3`
- Optional higher Open311 limits: set `SF311_OPEN311_API_KEY`
