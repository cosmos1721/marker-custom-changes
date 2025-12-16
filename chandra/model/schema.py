from dataclasses import dataclass, field
from typing import List, Any

from PIL import Image


@dataclass
class GenerationResult:
    raw: str
    token_count: int
    error: bool = False


@dataclass
class BatchInputItem:
    image: Image.Image
    prompt: str | None = None
    prompt_type: str | None = None


@dataclass
class ExtractedTableData:
    """A single extracted table with title and data"""
    table_title: str
    headers: List[str]
    transactionData: List[dict]
    page_number: int
    table_index: int


@dataclass
class TableDataResult:
    """Output containing all extracted tables"""
    tables: List[ExtractedTableData]
    total_tables: int


@dataclass
class BatchOutputItem:
    markdown: str
    html: str
    chunks: dict
    raw: str
    page_box: List[int]
    token_count: int
    images: dict
    error: bool
    table_data: TableDataResult | None = None
