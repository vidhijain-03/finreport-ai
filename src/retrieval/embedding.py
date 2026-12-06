from pathlib import Path

from sentence_transformers import SentenceTransformer
from pinecone_text.sparse import BM25Encoder


class EmbeddingModel:

    def __init__(self, config):

        self.config = config
        self.embedding_config = config["embedding"]

        self.dense_model = SentenceTransformer(
            self.embedding_config["model_name"]
        )

        self.sparse_model = BM25Encoder()

    def generate_dense_embeddings(self, texts):

        return self.dense_model.encode(
            texts,
            batch_size=self.embedding_config["batch_size"],
            normalize_embeddings=self.embedding_config[
                "normalize_embeddings"
            ]
        ).tolist()

    def generate_sparse_embeddings(self, texts, model_path):

        self.sparse_model.fit(texts)

        Path(model_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.sparse_model.dump(str(model_path))

        return self.sparse_model.encode_documents(texts)

    def generate_vectors(self, chunks, model_path):

        texts = [
            chunk["metadata"]["text"]
            for chunk in chunks
        ]

        dense_vectors = self.generate_dense_embeddings(texts)

        sparse_vectors = self.generate_sparse_embeddings(
            texts,
            model_path
        )

        vectors = []

        for chunk, dense, sparse in zip(
            chunks,
            dense_vectors,
            sparse_vectors
        ):

            vectors.append({
                "id": chunk["id"],
                "values": dense,
                "sparse_values": sparse,
                "metadata": chunk["metadata"]
            })

        return vectors

    def embed_query(self, query):

        if not query.strip():
            raise ValueError("Query cannot be empty")

        return self.dense_model.encode(
            query,
            normalize_embeddings=self.embedding_config[
                "normalize_embeddings"
            ],
            show_progress_bar=False
        ).tolist()