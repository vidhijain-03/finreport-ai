import re


class DocumentChunker:

    def __init__(self, config):
        self.config = config
        self.chunk_words = config["embedding"]["chunk_size"]

        if self.chunk_words <= 0:
            raise ValueError("chunk_size must be greater than zero")

    def create_chunks(self, elements, document_id, file_name):

        chunks = []
        buffer = []
        page = None

        def add(content, page_number):

            chunks.append({
                "id": f"{document_id}:{len(chunks) + 1}",
                "metadata": {
                    "page_number": page_number,
                    "file_name": file_name,
                    "text": content
                }
            })

        def flush():

            if buffer:
                add("\n".join(buffer), page)
                buffer.clear()

        for element in elements:

            p = element["page_number"]
            text = element["text"]

            if p != page:
                flush()
                page = p

            if not text.strip():
                continue

            # Preserve complete HTML tables
            if element["type"] == "table":
                flush()
                add(text, p)
                continue

            # Split normal text
            words = list(re.finditer(r"\S+", text))

            for start in range(0, len(words), self.chunk_words):

                end = min(start + self.chunk_words, len(words))

                piece = text[
                    words[start].start():words[end - 1].end()
                ]

                buffer_size = sum(
                    len(x.split()) for x in buffer
                )

                if buffer_size + len(piece.split()) > self.chunk_words:
                    flush()

                buffer.append(piece)

        flush()

        return chunks