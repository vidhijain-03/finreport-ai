import json
import math
from pathlib import Path
from pinecone import Pinecone
from src.retrieval.embedding import EmbeddingModel
from pinecone_text.sparse import BM25Encoder


class PineconeHelper:
    """Pinecone v7 helper: dense + BM25 sparse vectors in one index."""

    def __init__(self, logger, config, client=None, bm25_factory=None):
        self.__loggerObj = logger
        self.__config = config
        self.__model = EmbeddingModel(config)
        self.__client = client
        self.__bm25_factory = bm25_factory
        self.index = None

    def connect(self):
        if self.index is not None:
            return self.index
        settings = self.__config['pinecone']
        try:
            if self.__client is None:
                
                if not settings['api_key']:
                    raise ValueError('PINECONE_API_KEY is missing in .env')
                self.__client = Pinecone(api_key=settings['api_key'])
            description = self.__client.describe_index(settings['index_name'])
            if description.metric != 'dotproduct' or description.dimension != self.__config['embedding']['dimension']:
                raise ValueError('Use a dotproduct dense index with the configured embedding dimension')
            if not description.status['ready']:
                raise RuntimeError('Pinecone index is not ready')
            self.index = self.__client.Index(settings['index_name'])
            self.__loggerObj.info('Pinecone Index Connected Successfully')
            return self.index
        except Exception:
            self.__loggerObj.exception('Failed to connect Pinecone Index')
            raise

    def _bm25(self):
        if self.__bm25_factory is not None:
            return self.__bm25_factory()
        
        return BM25Encoder(**self.__config['sparse_embedding'])

    def _check_sparse(self, sparse):
        indices, values = sparse['indices'], sparse['values']
        if len(indices) != len(values) or len(indices) > self.__config['pinecone']['sparse_max_nonzero']:
            raise ValueError('Sparse vector exceeds configured limit or is malformed; reduce chunk size')
        if not all(math.isfinite(v) for v in values):
            raise ValueError('Non-finite sparse embedding')
        return {'indices': indices, 'values': values}

    def insertData(self, chunks, namespace, model_path):
        """Fit BM25 once per report, embed chunks, batch upsert. Raise on failure."""
        if not chunks:
            raise ValueError('No chunks to insert')
        settings = self.__config['pinecone']
        texts = [chunk['metadata']['text'] for chunk in chunks]
        bm25 = self._bm25()
        bm25.fit(texts)
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        # Caller uses a new namespace and publishes the manifest only on success.
        bm25.dump(str(model_path))
        index = self.connect()
        count = 0
        batch, batch_bytes = [], 1000

        def send():
            nonlocal count, batch_bytes
            if batch:
                response = index.upsert(vectors=batch, namespace=namespace)
                if response.upserted_count != len(batch):
                    raise RuntimeError('Pinecone did not acknowledge all batch records')
                count += response.upserted_count
                self.__loggerObj.info('Inserted %s/%s vectors', count, len(chunks))
                batch.clear()
                batch_bytes = 1000

        try:
            for start in range(0, len(chunks), settings['batch_size']):
                group = chunks[start:start+settings['batch_size']]
                group_text = [c['metadata']['text'] for c in group]
                dense = self.__model.generate_dense_embeddings(group_text)
                sparse = bm25.encode_documents(group_text)
                if len(dense) != len(group) or len(sparse) != len(group):
                    raise RuntimeError('Embedding count mismatch')
                for chunk, d, s in zip(group, dense, sparse):
                    record = {'id': chunk['id'], 'values': d, 'sparse_values': self._check_sparse(s), 'metadata': chunk['metadata']}
                    metadata_bytes = len(json.dumps(record['metadata'], ensure_ascii=False).encode('utf-8'))
                    if metadata_bytes > settings['metadata_max_bytes']:
                        raise ValueError('Pinecone metadata exceeds configured limit')
                    size = len(json.dumps(record, ensure_ascii=True).encode('utf-8')) + 2
                    if size + 1000 > settings['request_max_bytes']:
                        raise ValueError('Single vector exceeds configured request limit')
                    if batch and (len(batch) >= settings['batch_size'] or batch_bytes + size > settings['request_max_bytes']):
                        send()
                    batch.append(record)
                    batch_bytes += size
            send()
        except Exception:
            self.__loggerObj.exception('Upsert failed after %s acknowledged records', count)
            raise
        return {'insert_count': count, 'error_count': 0}

    def search(self, query, namespace, model_path):
        if not query.strip():
            raise ValueError('Query cannot be empty')
        settings = self.__config['retrieval']
        alpha = settings['alpha']
        if not 0 <= alpha <= 1:
            raise ValueError('alpha must be between 0 and 1')
        dense = self.__model.embed_query(query)
        sparse = self._check_sparse(self._bm25().load(str(model_path)).encode_queries(query))
        kwargs = {'vector': [v * alpha for v in dense], 'namespace': namespace, 'top_k': settings['top_k'], 'include_metadata': True, 'include_values': False}
        if sparse['indices'] and alpha < 1:
            kwargs['sparse_vector'] = {'indices': sparse['indices'], 'values': [v * (1-alpha) for v in sparse['values']]}
        else:
            # Empty sparse query: fall back to semantic retrieval.
            kwargs['vector'] = dense
        return self.connect().query(**kwargs).matches
