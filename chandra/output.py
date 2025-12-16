import hashlib
import json
import re
from dataclasses import dataclass, asdict
from functools import lru_cache

import six
from PIL import Image
from bs4 import BeautifulSoup
from markdownify import MarkdownConverter, re_whitespace

from chandra.settings import settings


@lru_cache
def _hash_html(html: str):
    return hashlib.md5(html.encode("utf-8")).hexdigest()


def get_image_name(html: str, div_idx: int):
    html_hash = _hash_html(html)
    return f"{html_hash}_{div_idx}_img.webp"


def extract_images(html: str, chunks: dict, image: Image.Image):
    images = {}
    div_idx = 0
    for idx, chunk in enumerate(chunks):
        div_idx += 1
        if chunk["label"] in ["Image", "Figure"]:
            img = chunk["content"].find("img")
            if not img:
                continue
            bbox = chunk["bbox"]
            try:
                block_image = image.crop(bbox)
            except ValueError:
                # Happens when bbox coordinates are invalid
                continue
            img_name = get_image_name(html, div_idx)
            images[img_name] = block_image
    return images


def parse_html(
    html: str, include_headers_footers: bool = False, include_images: bool = True
):
    soup = BeautifulSoup(html, "html.parser")
    top_level_divs = soup.find_all("div", recursive=False)
    out_html = ""
    image_idx = 0
    div_idx = 0
    for div in top_level_divs:
        div_idx += 1
        label = div.get("data-label")

        # Skip headers and footers if not included
        if label and not include_headers_footers:
            if label in ["Page-Header", "Page-Footer"]:
                continue
        if label and not include_images:
            if label in ["Image", "Figure"]:
                continue

        if label in ["Image", "Figure"]:
            img = div.find("img")
            img_src = get_image_name(html, div_idx)

            # If no tag, add one in
            if img:
                img["src"] = img_src
                image_idx += 1
            else:
                img = BeautifulSoup(f"<img src='{img_src}'/>", "html.parser")
                div.append(img)

        # Wrap text content in <p> tags if no inner HTML tags exist
        if label in ["Text"] and not re.search(
            "<.+>", str(div.decode_contents()).strip()
        ):
            # Add inner p tags if missing for text blocks
            text_content = str(div.decode_contents()).strip()
            text_content = f"<p>{text_content}</p>"
            div.clear()
            div.append(BeautifulSoup(text_content, "html.parser"))

        content = str(div.decode_contents())
        out_html += content
    return out_html


class Markdownify(MarkdownConverter):
    def __init__(
        self,
        inline_math_delimiters,
        block_math_delimiters,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.inline_math_delimiters = inline_math_delimiters
        self.block_math_delimiters = block_math_delimiters

    def convert_math(self, el, text, parent_tags):
        block = el.has_attr("display") and el["display"] == "block"
        if block:
            return (
                "\n"
                + self.block_math_delimiters[0]
                + text.strip()
                + self.block_math_delimiters[1]
                + "\n"
            )
        else:
            return (
                " "
                + self.inline_math_delimiters[0]
                + text.strip()
                + self.inline_math_delimiters[1]
                + " "
            )

    def convert_table(self, el, text, parent_tags):
        return "\n\n" + str(el) + "\n\n"

    def convert_a(self, el, text, parent_tags):
        text = self.escape(text)
        # Escape brackets and parentheses in text
        text = re.sub(r"([\[\]()])", r"\\\1", text)
        return super().convert_a(el, text, parent_tags)

    def escape(self, text, parent_tags=None):
        text = super().escape(text, parent_tags)
        if self.options["escape_dollars"]:
            text = text.replace("$", r"\$")
        return text

    def process_text(self, el, parent_tags=None):
        text = six.text_type(el) or ""

        # normalize whitespace if we're not inside a preformatted element
        if not el.find_parent("pre"):
            text = re_whitespace.sub(" ", text)

        # escape special characters if we're not inside a preformatted or code element
        if not el.find_parent(["pre", "code", "kbd", "samp", "math"]):
            text = self.escape(text)

        # remove trailing whitespaces if any of the following condition is true:
        # - current text node is the last node in li
        # - current text node is followed by an embedded list
        if el.parent.name == "li" and (
            not el.next_sibling or el.next_sibling.name in ["ul", "ol"]
        ):
            text = text.rstrip()

        return text


def parse_markdown(
    html: str, include_headers_footers: bool = False, include_images: bool = True
):
    html = parse_html(html, include_headers_footers, include_images)

    md_cls = Markdownify(
        heading_style="ATX",
        bullets="-",
        escape_misc=False,
        escape_underscores=True,
        escape_asterisks=True,
        escape_dollars=True,
        sub_symbol="<sub>",
        sup_symbol="<sup>",
        inline_math_delimiters=("$", "$"),
        block_math_delimiters=("$$", "$$"),
    )
    try:
        markdown = md_cls.convert(html)
    except Exception as e:
        print(f"Error converting HTML to Markdown: {e}")
        markdown = ""
    return markdown.strip()


@dataclass
class LayoutBlock:
    bbox: list[int]
    label: str
    content: str


def parse_layout(html: str, image: Image.Image, bbox_scale=settings.BBOX_SCALE):
    soup = BeautifulSoup(html, "html.parser")
    top_level_divs = soup.find_all("div", recursive=False)
    width, height = image.size
    width_scaler = width / bbox_scale
    height_scaler = height / bbox_scale
    layout_blocks = []
    for div in top_level_divs:
        bbox = div.get("data-bbox")

        try:
            bbox = json.loads(bbox)
            assert len(bbox) == 4, "Invalid bbox length"
        except Exception:
            try:
                bbox = bbox.split(" ")
                assert len(bbox) == 4, "Invalid bbox length"
            except Exception:
                bbox = [0, 0, 1, 1]

        bbox = list(map(int, bbox))
        # Normalize bbox
        bbox = [
            max(0, int(bbox[0] * width_scaler)),
            max(0, int(bbox[1] * height_scaler)),
            min(int(bbox[2] * width_scaler), width),
            min(int(bbox[3] * height_scaler), height),
        ]
        label = div.get("data-label", "block")
        content = str(div.decode_contents())
        layout_blocks.append(LayoutBlock(bbox=bbox, label=label, content=content))
    return layout_blocks


def parse_chunks(html: str, image: Image.Image, bbox_scale=settings.BBOX_SCALE):
    layout = parse_layout(html, image, bbox_scale=bbox_scale)
    chunks = [asdict(block) for block in layout]
    return chunks


@dataclass
class ExtractedTable:
    """A single extracted table with title and data"""
    table_title: str
    headers: list[str]
    transactionData: list[dict]
    page_number: int
    table_index: int


@dataclass  
class TableDataOutput:
    """Output containing all extracted tables"""
    tables: list[ExtractedTable]
    total_tables: int


def _get_cell_text(cell) -> str:
    """Extract text from a table cell, handling br tags and nested content."""
    if cell is None:
        return ""
    
    # Replace br tags with newlines for multi-line content
    for br in cell.find_all("br"):
        br.replace_with("\n")
    
    text = cell.get_text(separator=" ", strip=True)
    # Clean up multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def _is_title_row(row_cells: list, total_cols: int) -> tuple[bool, str]:
    """
    Check if a row is a title/merged header row rather than actual column headers.
    
    Returns (is_title, title_text)
    
    A row is considered a title row if:
    - It has only one cell with content that spans multiple columns
    - It has one cell with content and the rest are empty
    """
    non_empty_cells = []
    for cell in row_cells:
        text = _get_cell_text(cell)
        if text:
            colspan = int(cell.get("colspan", 1))
            non_empty_cells.append((cell, text, colspan))
    
    # If only one cell has content
    if len(non_empty_cells) == 1:
        cell, text, colspan = non_empty_cells[0]
        
        # Check if it's a spanning cell (colspan > 1) or if there are many empty columns
        if colspan > 1 or total_cols > 2:
            # Check if text looks like a title (longer text, not typical headers)
            typical_headers = {'date', 'description', 'amount', 'balance', 'type', 
                              'reference', 'ref', 'transaction', 'debit', 'credit',
                              'check', 'number', 'id', 'name', 'value', 'total',
                              'withdrawals', 'deposits'}
            text_lower = text.lower()
            
            # If text is long or doesn't look like a typical header
            if len(text) > 30 or text_lower not in typical_headers:
                return True, text
    
    return False, ""


def _find_header_row(rows: list, total_cols: int) -> tuple[int, str]:
    """
    Find the actual header row index, skipping title rows.
    
    Returns (header_row_index, title_text)
    """
    title_text = ""
    header_row_idx = 0
    
    # Check first few rows for title rows
    for i, row in enumerate(rows[:3]):  # Check first 3 rows max
        cells = row.find_all(["th", "td"])
        is_title, title = _is_title_row(cells, total_cols)
        
        if is_title:
            title_text = title
            header_row_idx = i + 1  # Header is the next row
        else:
            # Found a non-title row, this is likely the header
            break
    
    return header_row_idx, title_text


def _detect_repeating_header_pattern(headers: list[str]) -> tuple[bool, list[str], int]:
    """
    Detect if headers have a repeating pattern like:
    [Date, Ledger balance, Date, Ledger balance, Date, Ledger balance]
    
    Returns (is_repeating, base_headers, repeat_count)
    """
    if len(headers) < 4:
        return False, headers, 1
    
    # Try different repeat counts (2, 3, 4, etc.)
    for repeat_count in range(2, len(headers) // 2 + 1):
        if len(headers) % repeat_count != 0:
            continue
        
        base_len = len(headers) // repeat_count
        base_headers = headers[:base_len]
        
        # Check if all segments match the base
        is_match = True
        for seg in range(1, repeat_count):
            segment = headers[seg * base_len:(seg + 1) * base_len]
            # Normalize headers for comparison (ignore case, strip whitespace)
            base_normalized = [h.lower().strip() for h in base_headers]
            segment_normalized = [h.lower().strip() for h in segment]
            
            if base_normalized != segment_normalized:
                is_match = False
                break
        
        if is_match:
            return True, base_headers, repeat_count
    
    return False, headers, 1


def _flatten_multi_column_table(row_values_list: list[list[str]], 
                                 base_headers: list[str], repeat_count: int) -> list[dict]:
    """
    Flatten a multi-column repeating table into a single-column format.
    
    For a table like:
    | Date | Balance | Date | Balance | Date | Balance |
    | 01/01| 100     | 01/02| 200     | 01/03| 300     |
    | 01/04| 400     | 01/05| 500     |      |         |
    
    row_values_list = [
        ["01/01", "100", "01/02", "200", "01/03", "300"],
        ["01/04", "400", "01/05", "500", "", ""]
    ]
    
    Becomes:
    [{"Date": "01/01", "Balance": "100"}, 
     {"Date": "01/02", "Balance": "200"}, 
     {"Date": "01/03", "Balance": "300"},
     {"Date": "01/04", "Balance": "400"}, 
     {"Date": "01/05", "Balance": "500"}]
    
    Reading order: left to right, then top to bottom.
    """
    flattened = []
    base_len = len(base_headers)
    
    for row_values in row_values_list:
        # Extract data for each column group in this row (left to right)
        for group_idx in range(repeat_count):
            group_data = {}
            has_content = False
            
            for base_idx, base_header in enumerate(base_headers):
                # Calculate the position in the flat row values list
                value_idx = group_idx * base_len + base_idx
                
                if value_idx < len(row_values):
                    value = row_values[value_idx]
                    group_data[base_header] = value
                    if value and value.strip():
                        has_content = True
                else:
                    group_data[base_header] = ""
            
            # Only add if there's actual content (not all empty)
            if has_content:
                flattened.append(group_data)
    
    return flattened


def _extract_table_from_html(table_soup, page_number: int, table_index: int, 
                             external_title: str = "") -> ExtractedTable:
    """
    Extract structured data from an HTML table element.
    Handles multi-column repeating tables (e.g., Date|Balance|Date|Balance|Date|Balance).
    """
    # Find all rows (in tbody, thead, or directly under table)
    rows = table_soup.find_all("tr")
    
    if not rows:
        return ExtractedTable(
            table_title=external_title,
            headers=[],
            transactionData=[],
            page_number=page_number,
            table_index=table_index
        )
    
    # Get max columns count
    max_cols = 0
    for row in rows:
        cells = row.find_all(["th", "td"])
        col_count = sum(int(cell.get("colspan", 1)) for cell in cells)
        max_cols = max(max_cols, col_count)
    
    # Find header row (skipping title rows)
    header_row_idx, embedded_title = _find_header_row(rows, max_cols)
    
    # Use embedded title if no external title found
    title = external_title
    if embedded_title and not title:
        title = embedded_title
    elif embedded_title and title:
        title = f"{title} - {embedded_title}"
    
    # Ensure header_row_idx is valid
    if header_row_idx >= len(rows):
        header_row_idx = 0
    
    # Extract headers
    header_row = rows[header_row_idx]
    header_cells = header_row.find_all(["th", "td"])
    
    # Check if header row has th elements (explicitly marked as headers)
    has_th_headers = any(cell.name == "th" for cell in header_cells)
    
    headers = []
    for i, cell in enumerate(header_cells):
        header_text = _get_cell_text(cell)
        colspan = int(cell.get("colspan", 1))
        
        # Add header for each column it spans
        for j in range(colspan):
            if j == 0:
                headers.append(header_text if header_text else f"Column_{i}")
            else:
                headers.append(f"{header_text}_{j}" if header_text else f"Column_{i}_{j}")
    
    # Determine data rows
    data_start_idx = header_row_idx + 1 if (has_th_headers or header_row_idx > 0 or len(rows) > 1) else 0
    data_rows = rows[data_start_idx:]
    
    # If no data rows, use the rows after the first one
    if not data_rows and len(rows) > 1:
        data_rows = rows[1:]
    
    # Check for repeating header pattern BEFORE extracting data
    is_repeating, base_headers, repeat_count = _detect_repeating_header_pattern(headers)
    
    if is_repeating and repeat_count > 1:
        # For repeating headers, extract as list of values (not dict) to preserve order
        row_values_list = []
        for row in data_rows:
            cells = row.find_all(["th", "td"])
            
            # Skip rows that look like title rows
            is_title, _ = _is_title_row(cells, max_cols)
            if is_title:
                continue
            
            row_values = []
            for cell in cells:
                cell_text = _get_cell_text(cell)
                colspan = int(cell.get("colspan", 1))
                
                row_values.append(cell_text)
                # Add empty strings for spanned columns
                for j in range(1, colspan):
                    row_values.append("")
            
            # Pad to max columns
            while len(row_values) < len(headers):
                row_values.append("")
            
            row_values_list.append(row_values)
        
        # Flatten the multi-column table
        transaction_data = _flatten_multi_column_table(
            row_values_list, base_headers, repeat_count
        )
        final_headers = base_headers
    else:
        # Standard extraction for non-repeating tables
        transaction_data = []
        for row in data_rows:
            cells = row.find_all(["th", "td"])
            
            # Skip rows that look like title rows
            is_title, _ = _is_title_row(cells, max_cols)
            if is_title:
                continue
            
            row_data = {}
            col_idx = 0
            
            for cell in cells:
                cell_text = _get_cell_text(cell)
                colspan = int(cell.get("colspan", 1))
                
                for j in range(colspan):
                    if col_idx < len(headers):
                        header_key = headers[col_idx]
                    else:
                        header_key = f"Column_{col_idx}"
                    
                    if j == 0:
                        row_data[header_key] = cell_text
                    else:
                        row_data[header_key] = ""  # Empty for spanned columns
                        
                    col_idx += 1
            
            # Fill remaining columns with empty strings
            while col_idx < len(headers):
                row_data[headers[col_idx]] = ""
                col_idx += 1
            
            if row_data:
                transaction_data.append(row_data)
        
        final_headers = headers
    
    return ExtractedTable(
        table_title=title,
        headers=final_headers,
        transactionData=transaction_data,
        page_number=page_number,
        table_index=table_index
    )


def _find_table_title(layout_blocks: list, table_block_idx: int) -> str:
    """
    Try to find a title for the table by looking at blocks above it.
    Usually the title is a text block or section header right above the table.
    """
    if table_block_idx <= 0:
        return ""
    
    table_block = layout_blocks[table_block_idx]
    table_top = table_block.bbox[1]  # top y-coordinate of table
    
    # Look at blocks before the table
    for i in range(table_block_idx - 1, max(0, table_block_idx - 4), -1):
        block = layout_blocks[i]
        block_bottom = block.bbox[3]
        
        # Block should be above the table (its bottom is above table's top)
        # and relatively close
        if block_bottom <= table_top:
            distance = table_top - block_bottom
            if distance < 100:  # Within 100 pixels
                if block.label in ["Text", "Section-Header", "Caption"]:
                    # Parse the content to get text
                    soup = BeautifulSoup(block.content, "html.parser")
                    text = soup.get_text(separator=" ", strip=True)
                    if text and len(text.strip()) > 0 and len(text.strip()) < 200:
                        return text.strip()
    
    return ""


def parse_table_data(html: str, image: Image.Image, page_number: int = 0, 
                     bbox_scale=settings.BBOX_SCALE) -> TableDataOutput:
    """
    Extract all tables from the HTML output in structured TabularJSON format.
    
    Returns a TableDataOutput with:
    - tables: list of ExtractedTable objects
    - total_tables: count of tables found
    """
    layout_blocks = parse_layout(html, image, bbox_scale=bbox_scale)
    
    extracted_tables = []
    table_index = 0
    
    for idx, block in enumerate(layout_blocks):
        if block.label in ["Table", "Form", "Table-Of-Contents"]:
            # Find title from blocks above
            title = _find_table_title(layout_blocks, idx)
            
            # Parse the table HTML
            table_soup = BeautifulSoup(block.content, "html.parser")
            table_element = table_soup.find("table")
            
            if table_element:
                extracted = _extract_table_from_html(
                    table_element, 
                    page_number=page_number,
                    table_index=table_index,
                    external_title=title
                )
            else:
                # Try parsing the content as-is if no table tag found
                extracted = _extract_table_from_html(
                    table_soup,
                    page_number=page_number,
                    table_index=table_index,
                    external_title=title
                )
            
            extracted_tables.append(extracted)
            table_index += 1
    
    return TableDataOutput(
        tables=extracted_tables,
        total_tables=len(extracted_tables)
    )


def parse_tables_only(html: str, image: Image.Image, page_number: int = 0,
                      bbox_scale=settings.BBOX_SCALE) -> str:
    """
    Extract only table content from the HTML, returning HTML with tables only.
    """
    layout_blocks = parse_layout(html, image, bbox_scale=bbox_scale)
    
    table_html = ""
    for block in layout_blocks:
        if block.label in ["Table", "Form"]:
            table_html += block.content
    
    return table_html