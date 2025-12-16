from dataclasses import asdict
from typing import List

from chandra.model.hf import load_model, generate_hf
from chandra.model.schema import BatchInputItem, BatchOutputItem, TableDataResult, ExtractedTableData
from chandra.model.vllm import generate_vllm
from chandra.output import parse_markdown, parse_html, parse_chunks, extract_images, parse_table_data
from chandra.settings import settings


class InferenceManager:
    def __init__(self, method: str = "vllm"):
        assert method in ("vllm", "hf"), "method must be 'vllm' or 'hf'"
        self.method = method

        if method == "hf":
            self.model = load_model()
        else:
            self.model = None

    def generate(
        self, batch: List[BatchInputItem], max_output_tokens=None, **kwargs
    ) -> List[BatchOutputItem]:
        output_kwargs = {}
        if "include_images" in kwargs:
            output_kwargs["include_images"] = kwargs.pop("include_images")
        if "include_headers_footers" in kwargs:
            output_kwargs["include_headers_footers"] = kwargs.pop(
                "include_headers_footers"
            )
        bbox_scale = kwargs.pop("bbox_scale", settings.BBOX_SCALE)
        vllm_api_base = kwargs.pop("vllm_api_base", settings.VLLM_API_BASE)
        include_table_data = kwargs.pop("include_table_data", True)

        if self.method == "vllm":
            results = generate_vllm(
                batch,
                max_output_tokens=max_output_tokens,
                bbox_scale=bbox_scale,
                vllm_api_base=vllm_api_base,
                **kwargs,
            )
        else:
            results = generate_hf(
                batch,
                self.model,
                max_output_tokens=max_output_tokens,
                bbox_scale=bbox_scale,
                **kwargs,
            )

        output = []
        for page_idx, (result, input_item) in enumerate(zip(results, batch)):
            chunks = parse_chunks(result.raw, input_item.image, bbox_scale=bbox_scale)
            
            # Extract table data if requested
            table_data_result = None
            if include_table_data:
                raw_table_data = parse_table_data(
                    result.raw, input_item.image, 
                    page_number=page_idx, bbox_scale=bbox_scale
                )
                # Convert to schema types
                tables = [
                    ExtractedTableData(
                        table_title=t.table_title,
                        headers=t.headers,
                        transactionData=t.transactionData,
                        page_number=t.page_number,
                        table_index=t.table_index
                    )
                    for t in raw_table_data.tables
                ]
                table_data_result = TableDataResult(
                    tables=tables,
                    total_tables=raw_table_data.total_tables
                )
            
            output.append(
                BatchOutputItem(
                    markdown=parse_markdown(result.raw, **output_kwargs),
                    html=parse_html(result.raw, **output_kwargs),
                    chunks=chunks,
                    raw=result.raw,
                    page_box=[0, 0, input_item.image.width, input_item.image.height],
                    token_count=result.token_count,
                    images=extract_images(result.raw, chunks, input_item.image),
                    error=result.error,
                    table_data=table_data_result,
                )
            )
        return output
