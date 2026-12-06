import json
from pathlib import Path
from uuid import uuid4, UUID

from src.extraction.pdf_extractor import PdfFileHelper
from src.processing.chunker import DocumentChunker
from src.helpers.PineconeHelper import PineconeHelper


class IngestionPipeline:
    def __init__(self, logger, config):
        self.logger = logger
        self.config = config
        self.root = Path(Path(__file__).resolve().parents[2])
        self.pdf_helper =  PdfFileHelper()
        self.chunker = DocumentChunker(config)
        self.pinecone_helper = PineconeHelper(logger, config)

    def _path(self, kind, document_id):
        return self.root / self.config['paths'][kind] / f'{document_id}.json'

    def run(self, pdf_path, file_name=None):
        pdf_path = Path(pdf_path)
        file_name = Path(file_name or pdf_path.name).name
        if not pdf_path.is_file() or pdf_path.suffix.lower() != '.pdf':
            raise ValueError('Provide an existing PDF file')
        if pdf_path.stat().st_size > self.config['application']['max_upload_mb'] * 1024 * 1024:
            raise ValueError('PDF exceeds configured upload limit')
        document_id = uuid4().hex
        model_path = self._path('bm25', document_id)
        manifest = self._path('manifests', document_id)
        self.logger.info('Extracting %s (%s)', file_name, document_id)
        elements = self.pdf_helper.extract_pdf_content(pdf_path)
        chunks = self.chunker.create_chunks(elements, document_id, file_name)
        if not chunks:
            raise ValueError('No extractable chunks found')
        self.logger.info('Created %s chunks', len(chunks))
        try:
            counts = self.pinecone_helper.insertData(chunks, document_id, model_path)
            result = {'document_id': document_id, 'namespace': document_id, 'file_name': file_name, 'chunks': len(chunks), **counts, 'embedding_model': self.config['embedding']['model_name'], 'index_name': self.config['pinecone']['index_name']}
            manifest.parent.mkdir(parents=True, exist_ok=True)
            temp = manifest.with_suffix('.tmp')
            temp.write_text(json.dumps(result, indent=2), encoding='utf-8')
            temp.replace(manifest)
            return result
        except Exception:
            try:
                if self.pinecone_helper.index is not None:
                    self.pinecone_helper.index.delete(delete_all=True, namespace=document_id)
            except Exception:
                self.logger.exception('Cleanup failed; remove incomplete namespace %s manually', document_id)
            model_path.unlink(missing_ok=True)
            manifest.with_suffix('.tmp').unlink(missing_ok=True)
            raise

    def search(self, query, document_id):
        if UUID(document_id).hex != document_id:
            raise ValueError('Invalid document ID')
        record = json.loads(self._path('manifests', document_id).read_text(encoding='utf-8'))
        if record['embedding_model'] != self.config['embedding']['model_name'] or record['index_name'] != self.config['pinecone']['index_name']:
            raise ValueError('Embedding model or index changed; re-ingest the document')
        return self.pinecone_helper.search(query, document_id, self._path('bm25', document_id))
