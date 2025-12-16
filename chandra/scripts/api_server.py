"""
Chandra API Server

This module provides a FastAPI server with two main endpoints:
1. /convert - Full document conversion with multiple output formats
2. /extract-tables - Table-only extraction from documents

Usage:
    chandra_api_server --port 8001 --host 0.0.0.0
    
Or run programmatically:
    from chandra.scripts.api_server import app
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
"""

import base64
import io
import json
import os
import tempfile
import traceback
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Optional, Literal, List, Any

import click
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from PIL import Image

from chandra.input import load_file, load_image
from chandra.model import InferenceManager
from chandra.model.schema import BatchInputItem, BatchOutputItem
from chandra.settings import settings


# ============================================================================
# Pydantic Models for API
# ============================================================================

class ExtractedTable(BaseModel):
    """A single extracted table with title and data"""
    table_title: str
    headers: List[str]
    transactionData: List[dict]
    page_number: int
    table_index: int


class TableDataResponse(BaseModel):
    """Response model for table extraction"""
    tables: List[ExtractedTable]
    total_tables: int
    success: bool
    error: Optional[str] = None


class ConversionResponse(BaseModel):
    """Response model for document conversion"""
    success: bool
    output_format: str
    markdown: Optional[str] = None
    html: Optional[str] = None
    json_output: Optional[dict] = None
    table_data: Optional[TableDataResponse] = None
    images: Optional[dict] = None
    metadata: Optional[dict] = None
    error: Optional[str] = None


class ConvertRequest(BaseModel):
    """Request model for document conversion"""
    output_format: Literal["markdown", "html", "json", "table_data", "all"] = Field(
        default="markdown",
        description="Output format: markdown, html, json, table_data, or all"
    )
    page_range: Optional[str] = Field(
        default=None,
        description="Page range to convert (e.g., '0,1,2' or '0-5')"
    )
    include_images: bool = Field(
        default=True,
        description="Include images in output"
    )
    include_headers_footers: bool = Field(
        default=False,
        description="Include page headers and footers"
    )


class ExtractTablesRequest(BaseModel):
    """Request model for table extraction"""
    page_range: Optional[str] = Field(
        default=None,
        description="Page range to process (e.g., '0,1,2' or '0-5')"
    )
    output_format: Literal["table_data", "markdown", "html", "json"] = Field(
        default="table_data",
        description="Output format for extracted tables"
    )


# ============================================================================
# App Data and Lifespan
# ============================================================================

app_data = {}
UPLOAD_DIRECTORY = "./uploads"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage app lifespan - load model on startup, cleanup on shutdown."""
    os.makedirs(UPLOAD_DIRECTORY, exist_ok=True)
    
    # Initialize the inference manager (using vLLM by default)
    print("Initializing Chandra Inference Manager...")
    app_data["model"] = InferenceManager(method="vllm")
    print("Inference Manager ready!")
    
    yield
    
    if "model" in app_data:
        del app_data["model"]


# ============================================================================
# FastAPI App
# ============================================================================

app = FastAPI(
    title="Chandra API",
    description="""
    Chandra Document Processing API
    
    Two main endpoints:
    - `/convert` - Full document conversion (markdown, html, json, table_data)
    - `/extract-tables` - Extract only tables from documents
    
    Supports PDF and image files (PNG, JPG, JPEG, WebP, GIF, BMP, TIFF)
    """,
    version="1.0.0",
    lifespan=lifespan
)


# ============================================================================
# Helper Functions
# ============================================================================

def encode_images(images: dict) -> dict:
    """Convert PIL images to base64 encoded strings."""
    encoded = {}
    for img_name, pil_image in images.items():
        byte_stream = io.BytesIO()
        pil_image.save(byte_stream, format="WEBP")
        encoded[img_name] = base64.b64encode(byte_stream.getvalue()).decode("utf-8")
    return encoded


def merge_page_results(results: List[BatchOutputItem], output_format: str) -> dict:
    """Merge results from multiple pages into a single response."""
    all_markdown = []
    all_html = []
    all_tables = []
    all_chunks = []
    all_images = {}
    total_tokens = 0
    
    for page_idx, result in enumerate(results):
        all_markdown.append(result.markdown)
        all_html.append(result.html)
        all_chunks.extend(result.chunks)
        all_images.update(result.images)
        total_tokens += result.token_count
        
        if result.table_data:
            for table in result.table_data.tables:
                all_tables.append(ExtractedTable(
                    table_title=table.table_title,
                    headers=table.headers,
                    transactionData=table.transactionData,
                    page_number=table.page_number,
                    table_index=table.table_index
                ))
    
    return {
        "markdown": "\n\n".join(all_markdown),
        "html": "".join(all_html),
        "tables": all_tables,
        "total_tables": len(all_tables),
        "chunks": all_chunks,
        "images": encode_images(all_images),
        "metadata": {
            "num_pages": len(results),
            "total_tokens": total_tokens,
        }
    }


async def process_file(file: UploadFile, page_range: Optional[str] = None) -> tuple:
    """Process an uploaded file and return images."""
    # Save uploaded file temporarily
    suffix = os.path.splitext(file.filename)[1] if file.filename else ".pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        # Load images from file
        config = {"page_range": page_range} if page_range else {}
        images = load_file(tmp_path, config)
        return images, tmp_path
    except Exception as e:
        os.unlink(tmp_path)
        raise e


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/", response_class=HTMLResponse)
async def root():
    """Root endpoint with API documentation links."""
    return """
    <html>
        <head>
            <title>Chandra API</title>
            <style>
                body { font-family: Arial, sans-serif; max-width: 800px; margin: 50px auto; padding: 20px; }
                h1 { color: #333; }
                a { color: #007bff; }
                ul { line-height: 2; }
                .endpoint { background: #f5f5f5; padding: 10px; border-radius: 5px; margin: 10px 0; }
                code { background: #e9e9e9; padding: 2px 6px; border-radius: 3px; }
            </style>
        </head>
        <body>
            <h1>🔮 Chandra API</h1>
            <p>Document processing and table extraction API powered by Chandra VLM.</p>
            
            <h2>Quick Links</h2>
            <ul>
                <li><a href="/docs">📚 Interactive API Documentation (Swagger UI)</a></li>
                <li><a href="/redoc">📖 ReDoc Documentation</a></li>
                <li><a href="/health">❤️ Health Check</a></li>
            </ul>
            
            <h2>Endpoints</h2>
            
            <div class="endpoint">
                <h3>POST /convert</h3>
                <p>Convert documents to various formats (markdown, html, json, table_data)</p>
                <code>curl -X POST -F "file=@document.pdf" -F "output_format=markdown" http://localhost:8001/convert</code>
            </div>
            
            <div class="endpoint">
                <h3>POST /extract-tables</h3>
                <p>Extract only tables from documents</p>
                <code>curl -X POST -F "file=@document.pdf" http://localhost:8001/extract-tables</code>
            </div>
        </body>
    </html>
    """


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": "model" in app_data,
        "vllm_api_base": settings.VLLM_API_BASE
    }


@app.post("/convert", response_model=ConversionResponse)
async def convert_document(
    file: UploadFile = File(..., description="PDF or image file to convert"),
    output_format: str = Form(default="markdown", description="Output format: markdown, html, json, table_data, or all"),
    page_range: Optional[str] = Form(default=None, description="Page range (e.g., '0,1,2' or '0-5')"),
    include_images: bool = Form(default=True, description="Include images in output"),
    include_headers_footers: bool = Form(default=False, description="Include page headers and footers"),
):
    """
    Convert a document (PDF or image) to the specified format.
    
    **Output Formats:**
    - `markdown`: Markdown text
    - `html`: HTML content
    - `json`: Structured JSON with chunks and metadata
    - `table_data`: TabularJSON format with extracted tables
    - `all`: Returns all formats
    
    **Supported Files:**
    - PDF files
    - Images: PNG, JPG, JPEG, WebP, GIF, BMP, TIFF
    """
    if output_format not in ["markdown", "html", "json", "table_data", "all"]:
        raise HTTPException(status_code=400, detail="Invalid output_format")
    
    try:
        # Process the uploaded file
        images, tmp_path = await process_file(file, page_range)
        
        # Create batch input
        batch = [
            BatchInputItem(image=img, prompt_type="ocr_layout")
            for img in images
        ]
        
        # Run inference
        model = app_data.get("model")
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        results = model.generate(
            batch,
            include_images=include_images,
            include_headers_footers=include_headers_footers,
            include_table_data=True
        )
        
        # Merge results
        merged = merge_page_results(results, output_format)
        
        # Build response based on format
        response = ConversionResponse(
            success=True,
            output_format=output_format,
            metadata=merged["metadata"]
        )
        
        if output_format in ["markdown", "all"]:
            response.markdown = merged["markdown"]
        
        if output_format in ["html", "all"]:
            response.html = merged["html"]
        
        if output_format in ["json", "all"]:
            response.json_output = {
                "chunks": merged["chunks"],
                "metadata": merged["metadata"]
            }
        
        if output_format in ["table_data", "all"]:
            response.table_data = TableDataResponse(
                tables=merged["tables"],
                total_tables=merged["total_tables"],
                success=True
            )
        
        if include_images:
            response.images = merged["images"]
        
        # Cleanup
        os.unlink(tmp_path)
        
        return response
        
    except Exception as e:
        traceback.print_exc()
        return ConversionResponse(
            success=False,
            output_format=output_format,
            error=str(e)
        )


class ExtractTablesResponse(BaseModel):
    """Flexible response for table extraction supporting multiple formats"""
    success: bool
    output_format: str
    # For table_data/json format
    tables: Optional[List[ExtractedTable]] = None
    total_tables: Optional[int] = None
    # For markdown format
    markdown: Optional[str] = None
    # For html format
    html: Optional[str] = None
    error: Optional[str] = None


def _tables_to_markdown(tables: List[ExtractedTable]) -> str:
    """Convert extracted tables to markdown format."""
    markdown_parts = []
    
    for table in tables:
        # Add title
        if table.table_title:
            markdown_parts.append(f"## {table.table_title}\n")
        
        if not table.headers or not table.transactionData:
            continue
        
        # Build markdown table
        # Header row
        header_row = "| " + " | ".join(table.headers) + " |"
        separator = "| " + " | ".join(["---"] * len(table.headers)) + " |"
        
        markdown_parts.append(header_row)
        markdown_parts.append(separator)
        
        # Data rows
        for row in table.transactionData:
            values = [str(row.get(h, "")) for h in table.headers]
            data_row = "| " + " | ".join(values) + " |"
            markdown_parts.append(data_row)
        
        markdown_parts.append("")  # Empty line between tables
    
    return "\n".join(markdown_parts)


def _tables_to_html(tables: List[ExtractedTable]) -> str:
    """Convert extracted tables to HTML format."""
    html_parts = []
    
    for table in tables:
        # Add title
        if table.table_title:
            html_parts.append(f"<h3>{table.table_title}</h3>")
        
        if not table.headers or not table.transactionData:
            continue
        
        html_parts.append("<table border='1'>")
        
        # Header row
        html_parts.append("<thead><tr>")
        for header in table.headers:
            html_parts.append(f"<th>{header}</th>")
        html_parts.append("</tr></thead>")
        
        # Data rows
        html_parts.append("<tbody>")
        for row in table.transactionData:
            html_parts.append("<tr>")
            for header in table.headers:
                value = str(row.get(header, ""))
                html_parts.append(f"<td>{value}</td>")
            html_parts.append("</tr>")
        html_parts.append("</tbody>")
        
        html_parts.append("</table><br>")
    
    return "\n".join(html_parts)


@app.post("/extract-tables")
async def extract_tables(
    file: UploadFile = File(..., description="PDF or image file to extract tables from"),
    page_range: Optional[str] = Form(default=None, description="Page range (e.g., '0,1,2' or '0-5')"),
    output_format: str = Form(default="table_data", description="Output format: table_data, markdown, html, or json"),
):
    """
    Extract only tables from a document (PDF or image).
    
    This endpoint processes the document and returns only the extracted tables.
    
    **Output Formats:**
    - `table_data` or `json`: TabularJSON format (default) - structured JSON with headers and transactionData
    - `markdown`: Tables formatted as markdown
    - `html`: Tables formatted as HTML
    
    **Supported Files:**
    - PDF files  
    - Images: PNG, JPG, JPEG, WebP, GIF, BMP, TIFF
    """
    if output_format not in ["table_data", "json", "markdown", "html"]:
        raise HTTPException(status_code=400, detail="Invalid output_format. Use: table_data, json, markdown, or html")
    
    try:
        # Process the uploaded file
        images, tmp_path = await process_file(file, page_range)
        
        # Create batch input
        batch = [
            BatchInputItem(image=img, prompt_type="ocr_layout")
            for img in images
        ]
        
        # Run inference
        model = app_data.get("model")
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        results = model.generate(
            batch,
            include_images=False,  # Don't need images for table extraction
            include_headers_footers=False,
            include_table_data=True
        )
        
        # Extract all tables from all pages
        all_tables = []
        for page_idx, result in enumerate(results):
            if result.table_data:
                for table in result.table_data.tables:
                    all_tables.append(ExtractedTable(
                        table_title=table.table_title,
                        headers=table.headers,
                        transactionData=table.transactionData,
                        page_number=table.page_number,
                        table_index=table.table_index
                    ))
        
        # Cleanup
        os.unlink(tmp_path)
        
        # Build response based on output format
        if output_format in ["table_data", "json"]:
            return ExtractTablesResponse(
                success=True,
                output_format=output_format,
                tables=all_tables,
                total_tables=len(all_tables)
            )
        elif output_format == "markdown":
            markdown_output = _tables_to_markdown(all_tables)
            return ExtractTablesResponse(
                success=True,
                output_format=output_format,
                markdown=markdown_output,
                total_tables=len(all_tables)
            )
        elif output_format == "html":
            html_output = _tables_to_html(all_tables)
            return ExtractTablesResponse(
                success=True,
                output_format=output_format,
                html=html_output,
                total_tables=len(all_tables)
            )
        
    except Exception as e:
        traceback.print_exc()
        return TableDataResponse(
            tables=[],
            total_tables=0,
            success=False,
            error=str(e)
        )


@app.post("/convert-base64")
async def convert_base64(
    image_base64: str = Form(..., description="Base64 encoded image"),
    output_format: str = Form(default="markdown", description="Output format"),
    include_images: bool = Form(default=True),
    include_headers_footers: bool = Form(default=False),
):
    """
    Convert a base64 encoded image to the specified format.
    
    Useful for direct API calls without file uploads.
    """
    try:
        # Decode base64 image
        image_data = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        
        # Create batch input
        batch = [BatchInputItem(image=image, prompt_type="ocr_layout")]
        
        # Run inference
        model = app_data.get("model")
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded")
        
        results = model.generate(
            batch,
            include_images=include_images,
            include_headers_footers=include_headers_footers,
            include_table_data=True
        )
        
        result = results[0]
        
        # Build response
        response = {
            "success": True,
            "output_format": output_format,
        }
        
        if output_format in ["markdown", "all"]:
            response["markdown"] = result.markdown
        if output_format in ["html", "all"]:
            response["html"] = result.html
        if output_format in ["json", "all"]:
            response["json_output"] = {"chunks": result.chunks}
        if output_format in ["table_data", "all"]:
            if result.table_data:
                response["table_data"] = {
                    "tables": [asdict(t) for t in result.table_data.tables],
                    "total_tables": result.table_data.total_tables
                }
        
        if include_images:
            response["images"] = encode_images(result.images)
        
        return response
        
    except Exception as e:
        traceback.print_exc()
        return {"success": False, "error": str(e)}


# ============================================================================
# CLI Entry Point
# ============================================================================

@click.command()
@click.option("--port", type=int, default=8001, help="Port to run the API server on")
@click.option("--host", type=str, default="0.0.0.0", help="Host to bind the server to")
@click.option("--reload", is_flag=True, help="Enable auto-reload for development")
def main(port: int, host: str, reload: bool):
    """Start the Chandra API server."""
    import uvicorn
    
    print(f"""
    ╔══════════════════════════════════════════════════════════════╗
    ║                     Chandra API Server                       ║
    ╠══════════════════════════════════════════════════════════════╣
    ║  Starting on: http://{host}:{port}                          
    ║  Documentation: http://{host}:{port}/docs                   
    ║  vLLM Backend: {settings.VLLM_API_BASE}                     
    ╚══════════════════════════════════════════════════════════════╝
    """)
    
    uvicorn.run(
        "chandra.scripts.api_server:app",
        host=host,
        port=port,
        reload=reload
    )


if __name__ == "__main__":
    main()

