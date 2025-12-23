## Chandra API Quickstart

### Prerequisites
- Python 3.9+ and pip
- Access to a running vLLM endpoint; set `VLLM_API_BASE` to its base URL (e.g. `https://<host>:<port>/v1`)
- Poppler and Ghostscript available if your PDFs need them (same as main project requirements)

### Setup
```bash
cd /workspace/marker-custom-changes  # adjust path as needed
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -e .
export VLLM_API_BASE="https://<your-vllm-host>/v1"  # set before running
```


example 
# First, make sure the vLLM server is running (your existing setup)
# Set the vLLM endpoint if not localhost:8000
export VLLM_API_BASE="https://cffumvxs1ziu78-8000.proxy.runpod.net/v1"

# Then start the Chandra API server
chandra_api --port 8001 --host 0.0.0.0


### Run the API server
```bash
python -m chandra.scripts.api_server --host 0.0.0.0 --port 8080
# or if the entry point is available:
# chandra_api --host 0.0.0.0 --port 8080
```

Open docs at `http://<host>:8080/docs` (Swagger UI) or `http://<host>:8080/redoc`.

### Endpoints
- `POST /convert` – convert PDFs/images to `markdown`, `html`, `json`, `table_data`, or `all`
- `POST /extract-tables` – extract only tables; respects `output_format` = `table_data|json|markdown|html`

### Example: convert to markdown
```bash
curl -X POST \
  "http://<host>:8080/convert" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample.pdf;type=application/pdf" \
  -F "output_format=markdown"
```

### Example: tables only as markdown
```bash
curl -X POST \
  "http://<host>:8080/extract-tables" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample.pdf;type=application/pdf" \
  -F "output_format=markdown"
```

### Example: tables only as TabularJSON
```bash
curl -X POST \
  "http://<host>:8080/extract-tables" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample.pdf;type=application/pdf" \
  -F "output_format=table_data"
```

### Notes
- `page_range` form field supports comma-separated pages or ranges (e.g. `0,2-4`).
- Set `include_images` or `include_headers_footers` on `/convert` as needed.
- If the CLI entry point `chandra_api` is missing, reinstall with `pip install -e .`.

