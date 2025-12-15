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
        
        # Sort rows
        sorted_row_ids = sorted(rows_dict.keys())
        
        if not sorted_row_ids:
            return ExtractedTable(
                table_title=title,
                headers=[],
                transactionData=[],
                page_number=page_number,
                table_index=table_index
            )
        
        # Find header row (first row or rows marked as headers)
        header_row_id = sorted_row_ids[0]
        header_cells = rows_dict.get(header_row_id, {})
        
        # Check if first row cells are marked as headers
        first_row_is_header = any(
            cell.is_header for cell in header_cells.values()
        )
        
        # Get all column IDs
        all_col_ids = set()
        for row_data in rows_dict.values():
            all_col_ids.update(row_data.keys())
        sorted_col_ids = sorted(all_col_ids)
        
        # Extract headers
        headers = []
        for col_id in sorted_col_ids:
            cell = header_cells.get(col_id)
            if cell and cell.text_lines:
                header_text = " ".join(cell.text_lines).strip()
                headers.append(header_text if header_text else f"Column_{col_id}")
            else:
                headers.append(f"Column_{col_id}")
        
        # Extract data rows (skip header row)
        data_row_ids = sorted_row_ids[1:] if first_row_is_header or len(sorted_row_ids) > 1 else []
        
        # If no explicit header row, use first row as data too
        if not first_row_is_header and len(sorted_row_ids) == 1:
            data_row_ids = sorted_row_ids
            headers = [f"Column_{i}" for i in sorted_col_ids]
        
        transaction_data = []
        for row_id in data_row_ids:
            row_cells = rows_dict.get(row_id, {})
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

