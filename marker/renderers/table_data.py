from typing import Annotated, List, Dict, Any, Tuple
from pydantic import BaseModel

from marker.renderers import BaseRenderer
from marker.schema import BlockTypes
from marker.schema.blocks.tablecell import TableCell
from marker.schema.document import Document


class TableTransactionData(BaseModel):
    """A single row of table data with headers as keys"""
    pass  # Dynamic keys based on headers


class ExtractedTable(BaseModel):
    """A single extracted table with title and data"""
    table_title: str
    headers: List[str]
    transactionData: List[Dict[str, Any]]
    page_number: int
    table_index: int  # Index of the table on that page


class TableDataOutput(BaseModel):
    """Output containing all extracted tables"""
    tables: List[ExtractedTable]
    total_tables: int
    metadata: dict


class TableDataRenderer(BaseRenderer):
    """
    A renderer that extracts table data in a structured JSON format.
    
    Each table is extracted with:
    - table_title: The title/caption of the table (if found)
    - headers: The header row values
    - transactionData: Array of objects where keys are headers and values are cell data
    """

    table_blocks: Annotated[
        Tuple[BlockTypes, ...],
        "The block types to consider as tables.",
    ] = (BlockTypes.Table, BlockTypes.TableOfContents, BlockTypes.Form)
    
    include_empty_cells: Annotated[
        bool,
        "Whether to include empty cells in the output.",
    ] = True
    
    look_for_title_above: Annotated[
        int,
        "Number of blocks to look above the table for a title.",
    ] = 3

    def find_table_title(self, document: Document, page, table_block, page_blocks) -> str:
        """
        Try to find a title for the table by looking at blocks above it.
        Usually the title is a text block or section header right above the table.
        """
        table_top = table_block.polygon.bbox[1]  # top y-coordinate of table
        
        # Get blocks that are above the table
        candidate_blocks = []
        for block in page_blocks:
            if block.id == table_block.id:
                continue
            block_bottom = block.polygon.bbox[3]
            block_top = block.polygon.bbox[1]
            
            # Block should be above the table (its bottom is above table's top)
            # and relatively close
            if block_bottom <= table_top and (table_top - block_bottom) < 100:
                if block.block_type in [
                    BlockTypes.Text, 
                    BlockTypes.TextInlineMath,
                    BlockTypes.SectionHeader,
                    BlockTypes.Caption
                ]:
                    candidate_blocks.append((block, block_bottom))
        
        # Sort by proximity (closest to table first)
        candidate_blocks.sort(key=lambda x: -x[1])
        
        # Take the closest text block as the title
        for block, _ in candidate_blocks[:self.look_for_title_above]:
            text = block.raw_text(document)
            if text and len(text.strip()) > 0 and len(text.strip()) < 200:
                return text.strip()
        
        return ""

    def is_title_row(self, row_cells: Dict[int, TableCell], total_cols: int) -> Tuple[bool, str]:
        """
        Check if a row is a title/merged header row rather than actual column headers.
        
        Returns (is_title, title_text)
        
        A row is considered a title row if:
        - It has only one cell with content that spans multiple columns
        - It has one cell with content and the rest are empty
        - The content looks like a title (not typical header names like Date, Amount, etc.)
        """
        non_empty_cells = []
        for col_id, cell in row_cells.items():
            if cell.text_lines:
                text = " ".join(cell.text_lines).strip()
                if text:
                    non_empty_cells.append((col_id, cell, text))
        
        # If only one cell has content
        if len(non_empty_cells) == 1:
            col_id, cell, text = non_empty_cells[0]
            
            # Check if it's a spanning cell (colspan > 1) or if there are many empty columns
            if cell.colspan > 1 or total_cols > 2:
                # Check if text looks like a title (longer text, not typical headers)
                typical_headers = {'date', 'description', 'amount', 'balance', 'type', 
                                   'reference', 'ref', 'transaction', 'debit', 'credit',
                                   'check', 'number', 'id', 'name', 'value', 'total'}
                text_lower = text.lower()
                
                # If text is long or doesn't look like a typical header
                if len(text) > 30 or text_lower not in typical_headers:
                    return True, text
        
        # Check if first cell has all the content and looks like a title
        if len(non_empty_cells) == 1 and len(row_cells) > 2:
            _, cell, text = non_empty_cells[0]
            # Long text in first cell with many empty columns = likely title
            if len(text) > 20:
                return True, text
        
        return False, ""

    def find_header_row(
        self, 
        rows_dict: Dict[int, Dict[int, TableCell]], 
        sorted_row_ids: List[int],
        sorted_col_ids: List[int]
    ) -> Tuple[int, str]:
        """
        Find the actual header row index, skipping title rows.
        
        Returns (header_row_index, title_text)
        """
        title_text = ""
        header_row_idx = 0
        total_cols = len(sorted_col_ids)
        
        # Check first few rows for title rows
        for i, row_id in enumerate(sorted_row_ids[:3]):  # Check first 3 rows max
            row_cells = rows_dict.get(row_id, {})
            is_title, title = self.is_title_row(row_cells, total_cols)
            
            if is_title:
                title_text = title
                header_row_idx = i + 1  # Header is the next row
            else:
                # Found a non-title row, this is likely the header
                break
        
        return header_row_idx, title_text

    def extract_table_data(
        self, 
        document: Document, 
        table_block, 
        page_number: int,
        table_index: int,
        title: str
    ) -> ExtractedTable:
        """
        Extract structured data from a single table block.
        """
        # Get all table cells
        cells: List[TableCell] = []
        if table_block.structure:
            for cell_id in table_block.structure:
                cell = document.get_block(cell_id)
                if cell and cell.block_type == BlockTypes.TableCell:
                    cells.append(cell)
        
        if not cells:
            return ExtractedTable(
                table_title=title,
                headers=[],
                transactionData=[],
                page_number=page_number,
                table_index=table_index
            )
        
        # Organize cells by row and column
        rows_dict: Dict[int, Dict[int, TableCell]] = {}
        for cell in cells:
            if cell.row_id not in rows_dict:
                rows_dict[cell.row_id] = {}
            rows_dict[cell.row_id][cell.col_id] = cell
        
        # Sort rows and columns
        sorted_row_ids = sorted(rows_dict.keys())
        
        if not sorted_row_ids:
            return ExtractedTable(
                table_title=title,
                headers=[],
                transactionData=[],
                page_number=page_number,
                table_index=table_index
            )
        
        # Get all column IDs
        all_col_ids = set()
        for row_data in rows_dict.values():
            all_col_ids.update(row_data.keys())
        sorted_col_ids = sorted(all_col_ids)
        
        # Find the actual header row (skipping title rows)
        header_row_idx, embedded_title = self.find_header_row(rows_dict, sorted_row_ids, sorted_col_ids)
        
        # Use embedded title if no external title found
        if embedded_title and not title:
            title = embedded_title
        elif embedded_title and title:
            # Combine if both exist
            title = f"{title} - {embedded_title}"
        
        # Make sure header_row_idx is valid
        if header_row_idx >= len(sorted_row_ids):
            header_row_idx = 0
        
        header_row_id = sorted_row_ids[header_row_idx]
        header_cells = rows_dict.get(header_row_id, {})
        
        # Check if the header row cells are actually marked as headers
        first_row_is_header = any(
            cell.is_header for cell in header_cells.values()
        )
        
        # Extract headers from the header row
        headers = []
        for col_id in sorted_col_ids:
            cell = header_cells.get(col_id)
            if cell and cell.text_lines:
                header_text = " ".join(cell.text_lines).strip()
                headers.append(header_text if header_text else f"Column_{col_id}")
            else:
                headers.append(f"Column_{col_id}")
        
        # Determine data rows (everything after header, excluding title rows)
        data_start_idx = header_row_idx + 1 if (first_row_is_header or header_row_idx > 0 or len(sorted_row_ids) > 1) else 0
        data_row_ids = sorted_row_ids[data_start_idx:]
        
        # If we have no data rows but have headers, something is wrong
        # Try to use rows after the first one as data
        if not data_row_ids and len(sorted_row_ids) > 1:
            data_row_ids = sorted_row_ids[1:]
        
        # If still no data rows and only one row exists, use it as both header and data
        if not data_row_ids and len(sorted_row_ids) == 1:
            data_row_ids = sorted_row_ids
            headers = [f"Column_{i}" for i in sorted_col_ids]
        
        transaction_data = []
        for row_id in data_row_ids:
            row_cells = rows_dict.get(row_id, {})
            
            # Skip rows that look like title rows in the middle of the table
            is_title, _ = self.is_title_row(row_cells, len(sorted_col_ids))
            if is_title:
                continue
            
            row_data = {}
            
            for idx, col_id in enumerate(sorted_col_ids):
                header_key = headers[idx] if idx < len(headers) else f"Column_{col_id}"
                cell = row_cells.get(col_id)
                
                if cell and cell.text_lines:
                    cell_value = " ".join(cell.text_lines).strip()
                else:
                    cell_value = "" if self.include_empty_cells else None
                
                if cell_value is not None or self.include_empty_cells:
                    row_data[header_key] = cell_value
            
            if row_data:  # Only add non-empty rows
                transaction_data.append(row_data)
        
        # Clean up headers - remove empty headers if all values in that column are empty
        if transaction_data:
            non_empty_headers = []
            for header in headers:
                has_data = any(row.get(header, "").strip() for row in transaction_data)
                if has_data or header not in ["", "Column_0", "Column_1"]:
                    non_empty_headers.append(header)
            
            # Only use cleaned headers if we have some
            if non_empty_headers:
                # Filter transaction data to only include non-empty headers
                cleaned_data = []
                for row in transaction_data:
                    cleaned_row = {k: v for k, v in row.items() if k in non_empty_headers}
                    if cleaned_row:
                        cleaned_data.append(cleaned_row)
                
                if cleaned_data:
                    headers = non_empty_headers
                    transaction_data = cleaned_data
        
        return ExtractedTable(
            table_title=title,
            headers=headers,
            transactionData=transaction_data,
            page_number=page_number,
            table_index=table_index
        )

    def __call__(self, document: Document) -> TableDataOutput:
        """
        Extract all tables from the document in structured format.
        """
        extracted_tables = []
        
        for page in document.pages:
            page_blocks = list(page.children)
            table_index = 0
            
            for block in page.contained_blocks(document, self.table_blocks):
                if block.block_type not in self.table_blocks:
                    continue
                
                # Find title for this table
                title = self.find_table_title(document, page, block, page_blocks)
                
                # Extract table data
                table_data = self.extract_table_data(
                    document=document,
                    table_block=block,
                    page_number=page.page_id,
                    table_index=table_index,
                    title=title
                )
                
                extracted_tables.append(table_data)
                table_index += 1
        
        # Generate metadata
        document_output = document.render(self.block_config)
        metadata = self.generate_document_metadata(document, document_output)
        
        return TableDataOutput(
            tables=extracted_tables,
            total_tables=len(extracted_tables),
            metadata=metadata
        )
