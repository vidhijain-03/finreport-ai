# FinReportAI — Financial Report RAG System

FinReportAI is a Retrieval-Augmented Generation (RAG) application for querying financial reports in PDF format. It combines semantic retrieval and BM25 keyword retrieval in a single Pinecone index, reranks relevant document chunks, and uses a large language model (LLM) to generate answers grounded in the report.

The project is designed for financial questions involving revenue, net profit, earnings per share (EPS), operating margins, segment performance, annual comparisons, business strategy, and other information disclosed in financial reports.

## Features

- **PDF ingestion:** Extracts report content and splits it into searchable chunks.
- **Dense embeddings:** Uses Sentence Transformers to capture semantic relationships between questions and report content.
- **Sparse embeddings:** Uses `BM25Encoder` from `pinecone-text` for keyword-based retrieval.
- **Hybrid retrieval:** Combines dense and sparse vectors using configurable alpha weighting and Pinecone's dot-product metric.
- **Reranking:** Uses FlashRank to select relevant candidate chunks for answer generation.
- **Evidence-based answers:** Retains original source text and chunk metadata for evidence mapping. Exact supporting passages and citation validation depend on the answer-generation implementation.
- **Document isolation:** Stores each report in a separate Pinecone namespace and saves a report-specific BM25 model.
- **Report management:** Registers completed ingestions through a document manifest and exposes indexed reports through the API.
- **Web interface:** Provides PDF upload, indexed report selection, and question answering.
- **Logging:** Tracks extraction, embedding generation, acknowledged vector insertions, and errors.

## Architecture

```mermaid
flowchart TD
    A[Financial report PDF] --> B[PDF extraction and chunking]
    B --> C[Sentence Transformers dense embeddings]
    B --> D[Fit BM25 and encode sparse embeddings]
    C --> E[Batch upsert into Pinecone]
    D --> E
    D --> F[Save report-specific BM25 model]
    E --> G[Register completed report manifest]
    G --> H[Indexed reports]
    H --> I[User question]
    I --> J[Generate dense query embedding]
    I --> K[Generate BM25 query embedding]
    F --> K
    J --> L[Weighted hybrid search]
    K --> L
    E --> L
    L --> M[FlashRank reranking]
    M --> N[Relevant original chunks and metadata]
    N --> O[LLM answer generation]
    O --> P[Answer and supporting evidence]
```

The evidence stage represents the intended structured-evidence workflow. The backend must preserve metadata and validate citations for reliable source attribution.

## Technology Stack

| Component | Technology |
| --- | --- |
| Programming language | Python |
| API framework | FastAPI |
| Application server | Uvicorn |
| PDF extraction | PyMuPDF (`pymupdf` / `fitz`) |
| Dense embedding | Sentence Transformers / PyTorch |
| Sparse embedding | `pinecone-text` BM25Encoder |
| Vector database | Pinecone SDK 7.3.0 (Vectors API) |
| Reranking | FlashRank |
| Answer generation | Configured LLM provider |
| Frontend | HTML, CSS, JavaScript |
| Dependency management | uv |

## Project Structure

The following shows the project files referenced in the implementation; additional files and folders may exist in the repository.

```text
finreport-ai/
├── main.py                       # FastAPI application and endpoints
├── src/
│   ├── helpers/
│   │   └── PineconeHelper.py      # Index connection, upsert, hybrid search
│   ├── retrieval/
│   │   └── embedding.py          # Dense document and query embeddings
│   └── pipeline/
│       ├── ingestion.py          # PDF ingestion and report registration
│       └── rag_pipeline.py       # Retrieval, reranking, answer generation
└── static/
    ├── script.js                 # Frontend interactions
    └── style.css                 # Web interface styling
```

The configuration file, `.env`, dependency files, BM25 artifacts, and report manifests should be located according to the application's actual configuration. Their exact paths are not assumed here.

## Getting Started

### 1. Prerequisites

- Python compatible with the project's dependencies (Python 3.13.3 has been used in development).
- [uv](https://docs.astral.sh/uv/) package manager.
- A Pinecone account and API key.
- Credentials for the LLM provider configured in the application.
- Sufficient RAM and CPU resources for the selected embedding and reranking models.

### 2. Install dependencies

Open a terminal in the project directory. If the repository contains a `pyproject.toml` and uses uv, run:

```powershell
uv sync
```

If dependencies are instead maintained in a `requirements.txt`, use:

```powershell
uv venv
uv pip install -r requirements.txt
```

Use the existing dependency manifest rather than installing arbitrary latest versions. The current Pinecone helper targets SDK 7.3.0.

### 3. Set environment variables

Configure a local `.env` file (or environment variables supported by the application's configuration loader):

```dotenv
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=finreport-ai
```

Set the LLM provider credentials required by your application as well. Confirm that the configuration loader reads these variables; if it uses a JSON configuration file, update the corresponding index settings there.

Never commit `.env` or real API keys to version control.

### 4. Create the Pinecone index

FinReportAI uses the **single-index, bring-your-own-vectors** approach. The index must be a dense serverless index with `dotproduct` as the metric, and its dimension must match the actual embedding model output.

Run the following as a one-time setup script (for example, `create_index.py`):

```python
import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

api_key = os.environ["PINECONE_API_KEY"]
index_name = os.getenv("PINECONE_INDEX_NAME", "finreport-ai")
dimension = 1024  # Example: replace with your embedding model's dimension.

pc = Pinecone(api_key=api_key)

if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=dimension,
        metric="dotproduct",
        vector_type="dense",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

description = pc.describe_index(index_name)

if description.metric != "dotproduct" or description.dimension != dimension:
    raise ValueError(
        "Existing index is incompatible. Create a new index with "
        "the correct dimension and dotproduct metric."
    )

print(description)
```

You do not need a separate sparse index or integrated Pinecone embedding model. Each vector record stores `values` (dense), `sparse_values` (BM25), and `metadata`.

An existing cosine index cannot be converted to a dot-product index just by editing local configuration. Create a new compatible index and use its name in the application.

### 5. Configure retrieval and ingestion

Merge the following example into your existing JSON configuration. Preserve the actual embedding model name, dimension, normalization setting, sparse embedding settings, and other application configuration keys.

```json
{
  "pinecone": {
    "api_key": "",
    "index_name": "finreport-ai",
    "metric": "dotproduct",
    "cloud": "aws",
    "region": "us-east-1",
    "batch_size": 16,
    "sparse_max_nonzero": 2048,
    "metadata_max_bytes": 40960,
    "request_max_bytes": 1900000
  },
  "retrieval": {
    "alpha": 0.5,
    "top_k": 20,
    "final_top_k": 5
  }
}
```

These are suggested starting values, not benchmarked optimum settings. The empty API key is a placeholder; inject the actual key securely through the environment or the existing configuration loader.

| Setting | Description |
| --- | --- |
| `pinecone.batch_size` | Maximum number of chunks in a processing group and records in an upsert batch, subject to request size. |
| `sparse_max_nonzero` | Maximum allowed nonzero sparse entries per vector. |
| `metadata_max_bytes` | Metadata size guard per record. |
| `request_max_bytes` | Conservative estimated upsert request size guard. |
| `retrieval.alpha` | Dense/sparse query weighting coefficient between 0 and 1. |
| `retrieval.top_k` | Number of candidate chunks returned by Pinecone. |
| `retrieval.final_top_k` | Intended number of chunks retained after reranking; wire this into the reranker's `top_k` if needed. |

The original search method reads `alpha` and `top_k`, not `bm25_top_k`, `semantic_top_k`, or `rrf_k`. Those RRF settings can be removed only if no other component uses them. JSON values must be literal numbers (`40960`, not `40 * 1024`).

### 6. Start the application

From the project root:

```powershell
uv run main.py
```

Open the web interface at [http://127.0.0.1:8000](http://127.0.0.1:8000).

Upload a financial report PDF, allow ingestion to finish successfully, refresh the indexed reports list, select the report, and enter a question.

## How the RAG Pipeline Works

### Document ingestion

1. Extract text and available table content from the PDF.
2. Split the report into chunks with unique IDs and source metadata.
3. Fit BM25 on all chunks belonging to that report and save the fitted encoder.
4. Generate dense and sparse embeddings for each processing group.
5. Validate sparse vectors, metadata sizes, and estimated request sizes.
6. Upsert records into the report's Pinecone namespace and verify acknowledgements.
7. Publish the document manifest only after ingestion succeeds.

Example vector structure (shortened for readability):

```json
{
  "id": "chunk_001",
  "values": [0.12, 0.34, 0.56],
  "sparse_values": {
    "indices": [101, 205],
    "values": [0.7, 0.4]
  },
  "metadata": {
    "text": "Original report chunk text",
    "page_number": 16
  }
}
```

The dense vector shown above is illustrative; real vectors must match the index dimension. Page metadata field names depend on the actual chunking implementation.

### Hybrid retrieval

For a question, the application generates a dense query embedding and encodes a sparse query using the BM25 model fitted on the selected report. The two query vectors are weighted as follows:

```text
weighted_dense  = alpha * dense_query
weighted_sparse = (1 - alpha) * sparse_query

hybrid_score = alpha * dense_score + (1 - alpha) * sparse_score
```

| Alpha | Retrieval behavior |
| ---: | --- |
| 0.00 | Sparse-only scoring when the sparse query is nonempty |
| 0.25 | Higher keyword weighting |
| 0.50 | Equal weighting coefficients |
| 0.75 | Higher semantic weighting |
| 1.00 | Dense-only scoring |

Dense and BM25 scores may have different scales, so equal coefficients do not guarantee equal contributions to ranking. Tune alpha using a representative evaluation dataset. In the current helper, an empty sparse query falls back to dense retrieval, including when alpha is zero.

Changing alpha or `top_k` does not require re-indexing.

### Reranking and evidence

The reranker scores candidate chunks against the query and retains the highest-ranked originals. Preserve IDs, original HTML/text, page metadata and retrieval/reranking scores instead of returning only a space-joined string.

A structured evidence workflow should assign stable evidence labels within each answer request, provide these labels with the original chunks to the LLM, then map selected labels to the original metadata. Validate any supporting quote against the source. Retrieved chunks are candidate evidence, not proof that a generated claim is supported.

Example desired answer payload (illustrative, not a confirmed API contract):

```json
{
  "answer": "Infosys reported consolidated revenue of ₹1,78,650 crore in FY 2026.",
  "evidence": [
    {
      "evidence_id": "E1",
      "chunk_id": "chunk_001",
      "page_number": 16,
      "supporting_text": "Revenues 1,78,650"
    }
  ]
}
```

The answer and evidence should distinguish standalone from consolidated values, retain currency units and fiscal years, preserve table row/column relationships, and abstain when the report does not support the question.

## API Overview

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/` | Web application |
| GET | `/info` | Application information |
| GET | `/documents` | List registered reports |
| POST | `/upload` | Upload and ingest a report PDF |
| POST | `/answer` | Submit a question for a selected report (verify route in `main.py`) |

The `/documents` endpoint has been observed returning this structure when no reports have been registered:

```json
{
  "success": true,
  "total_documents": 0,
  "documents": []
}
```

The answer handler uses `query` and `document_id`. For example, if it is exposed at `/answer`:

```json
{
  "query": "What was Infosys consolidated revenue in FY 2026?",
  "document_id": "your_registered_document_id"
}
```

Check the route definitions, request schema, and upload field name in `main.py` (or the FastAPI `/docs` page if enabled) before integrating an external client.

## Evaluation

For the Infosys Integrated Annual Report 2025–26 sample, use questions covering financial figures, keyword matches, paraphrases, table comparisons, numerical reasoning and unanswerable queries.

| Question | Expected answer |
| --- | --- |
| What was Infosys consolidated revenue in FY 2026? | ₹1,78,650 crore |
| What was consolidated net profit attributable to owners in FY 2026? | ₹29,440 crore |
| What was the basic EPS in FY 2026? | ₹71.58 |
| Which geographic region accounted for the largest revenue share? | North America, 56.1% |
| How much did consolidated revenue increase from FY 2025 to FY 2026? | ₹15,660 crore |
| What was the audited FY 2028 revenue? | Not available in the supplied FY 2026 report |

Keep the evaluation dataset separate from indexed report content. Use PDF page numbers consistently; the example report contains two-page spreads with printed page numbers different from PDF page indices.

Recommended evaluation metrics:

- **Retrieval:** Hit Rate@K, Recall@K and Mean Reciprocal Rank (MRR), using labelled relevant chunks or pages.
- **Answer quality:** Correctness, relevance, faithfulness to retrieved context, financial numerical accuracy and citation accuracy.
- **Hallucination control:** Abstention accuracy on unsupported questions.
- **Performance:** PDF ingestion time, dense embedding latency, retrieval time, reranking time and end-to-end response latency.

Compare alpha values `0.0`, `0.25`, `0.5`, `0.75` and `1.0` while holding other settings constant. Consider the dense fallback when interpreting sparse-only experiments.

## Troubleshooting

| Issue | Resolution |
| --- | --- |
| Index metric or dimension mismatch | Verify the actual index uses `dotproduct` and matches the model output dimension. |
| `NameResolutionError` / `getaddrinfo failed` | Test Python DNS with `socket.gethostbyname("api.pinecone.io")`, then check the Windows resolver and HTTPS connectivity. This error is not inherently an SDK-version issue. |
| Very slow dense embedding generation | Benchmark CPU FP32 against FP16, monitor RAM and test smaller inference batches using representative chunks. |
| `KeyError: sparse_max_nonzero` (or other config key) | Validate required configuration fields at startup before running expensive embedding operations. |
| `AttributeError: EmbeddingModel ... embed_query` | Implement query encoding with the same model and compatible normalization settings used during ingestion. |
| Indexed reports dropdown is empty | Check whether ingestion has completed, whether Pinecone records exist, and whether the report manifest is registered. |
| `404 Namespace not found` during cleanup | A failed ingestion may never have created a namespace. Handle the confirmed missing-namespace response without masking the original error. |
| Evidence is difficult to locate | Inspect retrieval candidates and reranking results separately. Preserve IDs and source metadata, and check reranker truncation of long HTML tables. |

To diagnose an empty report list, check the `/documents` endpoint and inspect index statistics:

```python
print(pc.Index(index_name).describe_index_stats())
```

Do not re-upload a large report until you establish whether an existing namespace and manifest can be reused.

## Performance and Operational Considerations

- Use the same embedding model and compatible normalization for document and query embeddings; changing the model typically requires re-indexing.
- For CPU execution, benchmark `device="cpu"` with `model_kwargs={"dtype": torch.float32}` and smaller inference batches (such as 4) before processing a large report. This is a proposed optimization, not a measured speedup.
- Validate configuration and sparse vectors before expensive dense inference.
- Flush completed vector groups promptly and log acknowledged insertions.
- Keep the fitted BM25 model and manifest associated with the corresponding namespace; the vectors alone are insufficient for report-specific hybrid retrieval.
- Avoid exposing credentials, report contents, or sensitive evidence in production logs.
- For production deployment, consider authentication, upload limits, durable job status, timeouts, retries, and cleanup of incomplete ingestions.

## Roadmap

- Benchmark and optimize CPU embedding generation.
- Add persistent ingestion progress and resumable processing.
- Improve table-aware chunking and overlapping reranker views.
- Validate exact evidence snippets and page citations programmatically.
- Add automated retrieval and answer-quality regression tests.
- Compare hybrid weighting, reranking configurations, and retrieval strategies.

## License

A license has not been specified in the supplied project information. Add the repository's chosen license before distributing the project.
