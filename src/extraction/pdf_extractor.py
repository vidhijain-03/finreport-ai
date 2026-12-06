import fitz
from html import escape

class PdfFileHelper:
    def __init__(self):
        pass

    def table_to_html(self, table):

        rows = table.extract()
        html_parts = ["<table>"]

        if table.header.external:
            html_parts.append("<thead><tr>")

            for header in table.header.names:
                html_parts.append(
                    f"<th>{escape(header or '')}</th>"
                )

            html_parts.append("</tr></thead>")

        html_parts.append("<tbody>")

        for row_index, row in enumerate(rows):

            html_parts.append("<tr>")

            for cell in row:

                value = escape(cell or "").replace("\n", "<br>")

                if row_index == 0 and not table.header.external:
                    tag = "th"
                else:
                    tag = "td"

                html_parts.append(
                    f"<{tag}>{value}</{tag}>"
                )

            html_parts.append("</tr>")

        html_parts.append("</tbody></table>")

        return "\n".join(html_parts)

    def extract_page_content(self, page):

        elements = []
        table_regions = []

        # Step 1: Normalize page rotation
        if page.rotation != 0:
            page.remove_rotation()

        # Step 2: Detect tables
        tables = page.find_tables(
            vertical_strategy="text",
            horizontal_strategy="lines"
        )

        # Step 3: Extract tables
        for table in tables.tables:

            bbox = fitz.Rect(table.bbox)
            table_regions.append(bbox)

            if table.header.external:
                header_bbox = fitz.Rect(table.header.bbox)
                table_regions.append(header_bbox)
                bbox = bbox | header_bbox

            elements.append({
                "type": "table",
                "page_number": page.number + 1,
                "bbox": tuple(bbox),
                "text": self.table_to_html(table)
            })

        # Step 4: Extract structured text
        blocks = page.get_text(
            "dict",
            flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES
        )["blocks"]

        for block in blocks:

            if block["type"] != 0:
                continue

            text_lines = []
            block_bbox = None

            for line in block["lines"]:

                line_text = []

                for span in line["spans"]:

                    span_bbox = fitz.Rect(span["bbox"])

                    # Check whether the span belongs to a table
                    inside_table = any(
                        (
                            (span_bbox & region).get_area()
                            / max(span_bbox.get_area(), 0.001)
                        ) > 0.5
                        for region in table_regions
                    )

                    if inside_table:
                        continue

                    text = span["text"]

                    if not text.strip():
                        continue

                    line_text.append(text)

                    if block_bbox is None:
                        block_bbox = span_bbox
                    else:
                        block_bbox = block_bbox | span_bbox

                if line_text:
                    text_lines.append("".join(line_text))

            text = "\n".join(text_lines).strip()

            if text and block_bbox is not None:

                elements.append({
                    "type": "text",
                    "page_number": page.number + 1,
                    "bbox": tuple(block_bbox),
                    "text": text
                })

        # Step 5: Sort by visual position
        elements.sort(
            key=lambda element: (
                element["bbox"][1],
                element["bbox"][0]
            )
        )

        # Step 6: Remove bbox from final output
        for element in elements:
            element.pop("bbox", None)

        return elements

    def extract_pdf_content(self, pdf_path):
        pdf_document = fitz.open(pdf_path)
        all_elements = []

        for page in pdf_document:
            page_elements = self.extract_page_content(page)
            all_elements.extend(page_elements)

        return all_elements