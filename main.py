import os
import tempfile
from pathlib import Path
from typing import Literal, Optional
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
import uvicorn

from marker.converters.pdf import PdfConverter
from marker.converters.table import TableConverter
from marker.models import create_model_dict
from marker.output import text_from_rendered
from marker.config.parser import ConfigParser

# Initialize FastAPI app
app = FastAPI(
    title="Marker PDF Converter API",
    description="API for converting PDFs to various formats using Marker",
    version="1.0.0"
)

# Global model dictionary (loaded once at startup)
models = None

@app.on_event("startup")
async def load_models():
    """Load ML models on startup"""
    global models
    print("Loading Marker models... This may take a few minutes on first run.")
    models = create_model_dict()
    print("Models loaded successfully!")

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Marker PDF Converter API",
        "endpoints": {
            "/convert": "Convert full PDF document (supports all content types)",
            "/convert/tables": "Convert PDF focusing only on tables and forms"
        },
        "supported_formats": ["markdown", "json", "html", "chunks", "table_data"]
    }

@app.post("/convert")
async def convert_pdf(
    file: UploadFile = File(..., description="PDF file to convert"),
    output_format: Literal["markdown", "json", "html", "chunks", "table_data"] = Query(
        default="markdown",
        description="Output format for the converted document"
    ),
    page_range: Optional[str] = Query(
        default=None,
        description="Page range to convert (e.g., '0,5-10,20')"
    )
):
    """
    Convert a PDF document to the specified format.
    
    This endpoint uses the standard PdfConverter which processes:
    - All document content (text, tables, images, equations, etc.)
    - Headers, footers, page numbers
    - Document structure and formatting
    
    **Supported formats:**
    - `markdown`: Clean markdown with tables, math, images
    - `json`: Structured JSON with block hierarchy
    - `html`: Full HTML document
    - `chunks`: Flattened blocks for RAG
    - `table_data`: Structured table extraction (custom format)
    """
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    # Create temporary file to save uploaded PDF
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
        content = await file.read()
        tmp_file.write(content)
        tmp_file_path = tmp_file.name
    
    try:
        # Build configuration
        config = {
            "output_format": output_format,
        }
        
        if page_range:
            from marker.util import parse_range_str
            config["page_range"] = parse_range_str(page_range)
        
        config_parser = ConfigParser(config)
        
        # Create converter
        converter = PdfConverter(
            config=config_parser.generate_config_dict(),
            artifact_dict=models,
            processor_list=config_parser.get_processors(),
            renderer=config_parser.get_renderer(),
        )
        
        # Convert the PDF
        rendered = converter(tmp_file_path)
        
        # Extract text/data from rendered output
        text, file_ext, images = text_from_rendered(rendered)
        
        # Prepare response
        response = {
            "status": "success",
            "filename": file.filename,
            "output_format": output_format,
            "page_count": converter.page_count if hasattr(converter, 'page_count') else None,
            "content": text,
            "metadata": rendered.metadata if hasattr(rendered, 'metadata') else None,
        }
        
        # Add images info if available
        if images:
            response["images"] = {
                "count": len(images),
                "image_names": list(images.keys())
            }
        
        return JSONResponse(content=response)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Conversion failed: {str(e)}")
    
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_file_path):
            os.remove(tmp_file_path)

@app.post("/convert/tables")
async def convert_pdf_tables_only(
    file: UploadFile = File(..., description="PDF file to convert"),
    output_format: Literal["markdown", "json", "html", "chunks", "table_data"] = Query(
        default="table_data",
        description="Output format for the extracted tables"
    ),
    page_range: Optional[str] = Query(
        default=None,
        description="Page range to convert (e.g., '0,5-10,20')"
    )
):
    """
    Convert a PDF focusing ONLY on tables, forms, and table of contents.
    
    This endpoint uses the TableConverter which:
    - Ignores all regular text, images, and other content
    - Focuses specifically on tables, forms, and TOC
    - Provides more accurate table extraction
    - Faster processing than full document conversion
    
    **Best for:** Documents with complex tables, financial statements, data reports
    
    **Supported formats:**
    - `markdown`: Tables in markdown format
    - `json`: Structured JSON with table cells
    - `html`: HTML tables
    - `chunks`: Flattened table blocks
    - `table_data`: Structured table extraction with headers/data (recommended)
    """
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    # Create temporary file to save uploaded PDF
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
        content = await file.read()
        tmp_file.write(content)
        tmp_file_path = tmp_file.name
    
    try:
        # Build configuration
        config = {
            "output_format": output_format,
        }
        
        if page_range:
            from marker.util import parse_range_str
            config["page_range"] = parse_range_str(page_range)
        
        config_parser = ConfigParser(config)
        
        # Create TableConverter (specialized for tables)
        converter = TableConverter(
            config=config_parser.generate_config_dict(),
            artifact_dict=models,
            processor_list=config_parser.get_processors(),
            renderer=config_parser.get_renderer(),
        )
        
        # Convert the PDF (tables only)
        rendered = converter(tmp_file_path)
        
        # Extract text/data from rendered output
        text, file_ext, images = text_from_rendered(rendered)
        
        # Prepare response
        response = {
            "status": "success",
            "filename": file.filename,
            "converter_type": "table_only",
            "output_format": output_format,
            "page_count": converter.page_count if hasattr(converter, 'page_count') else None,
            "content": text,
            "metadata": rendered.metadata if hasattr(rendered, 'metadata') else None,
        }
        
        # For table_data format, add summary
        if output_format == "table_data" and hasattr(rendered, 'total_tables'):
            response["summary"] = {
                "total_tables": rendered.total_tables,
                "tables": [
                    {
                        "title": table.table_title,
                        "page": table.page_number,
                        "headers": table.headers,
                        "row_count": len(table.transactionData)
                    }
                    for table in rendered.tables
                ]
            }
        
        return JSONResponse(content=response)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Table conversion failed: {str(e)}")
    
    finally:
        # Clean up temporary file
        if os.path.exists(tmp_file_path):
            os.remove(tmp_file_path)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": models is not None
    }

if __name__ == "__main__":
    print("Starting Marker PDF Converter API...")
    print("Note: First run will download ML models (~3GB), please be patient.")
    print("\nOnce started, visit http://localhost:8000/docs for interactive API documentation")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False  #  Set to True for development
    )

