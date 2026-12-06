import json
import shutil

from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.config.ConfigHelper import ConfigHelper
from src.utils.logger import LoggerHelper
from src.pipeline.ingestion import IngestionPipeline
from src.pipeline.rag_pipeline import AnswerGenerator


class QueryRequest(BaseModel):
    query: str
    document_id: str


def create_app(
    config=None,
    project_root=None,
    pipeline=None,
    answer_generator=None
):

    # Initialize configuration
    helper = ConfigHelper() if config is None else None

    config = helper.config if helper else config

    root = Path(
        project_root or Path(__file__).resolve().parent
    )

    # Initialize logger
    logger = LoggerHelper(config).get_logger()

    # Directory paths
    uploads = root / config["paths"]["uploads"]
    manifests = root / config["paths"]["manifests"]

    # Initialize application components
    @asynccontextmanager
    async def lifespan(app):

        logger.info("Starting FinReport AI")

        uploads.mkdir(parents=True, exist_ok=True)
        manifests.mkdir(parents=True, exist_ok=True)

        app.state.pipeline = (
            pipeline if pipeline is not None
            else IngestionPipeline(
                logger,
                config
            )
        )

        app.state.answer_generator = (
            answer_generator
            if answer_generator is not None
            else AnswerGenerator(
                logger,
                config,
                ingestion_pipeline=app.state.pipeline
            )
        )

        logger.info("Application initialized successfully")

        try:
            yield
        finally:
            logger.info("FinReport AI shutting down")

    # Initialize FastAPI
    app = FastAPI(
        title=config["application"]["title"],
        lifespan=lifespan
    )

    # Mount CSS and JavaScript files
    app.mount(
        "/static",
        StaticFiles(
            directory=root / config["paths"]["static"]
        ),
        name="static"
    )

    # HTML homepage
    @app.get("/", include_in_schema=False)
    def home():

        return FileResponse(
            root
            / config["paths"]["templates"]
            / "index.html"
        )

    # Application information
    @app.get("/info")
    def info():

        return {
            "name": config["application"]["title"],
            "provider": "gemini",
            "max_upload_mb": config["application"]["max_upload_mb"]
        }

    # Application health
    @app.get("/health")
    def health():

        return {
            "status": "UP"
        }

    # Fetch indexed documents
    @app.get("/documents")
    def documents():

        try:

            records = [
                json.loads(
                    path.read_text(encoding="utf-8")
                )
                for path in sorted(manifests.glob("*.json"))
            ]

            return {
                "success": True,
                "total_documents": len(records),
                "documents": records
            }

        except Exception as exc:

            logger.exception(
                "Cannot read document manifests"
            )

            raise HTTPException(
                status_code=500,
                detail="Cannot list documents"
            ) from exc

    # Upload PDF and execute ingestion pipeline
    @app.post("/upload")
    def upload(file: UploadFile = File(...)):

        name = Path(
            (file.filename or "").replace("\\", "/")
        ).name

        folder = uploads / uuid4().hex

        path = folder / name

        try:

            if not name.lower().endswith(".pdf"):

                raise HTTPException(
                    status_code=400,
                    detail="Only PDF files are supported"
                )

            folder.mkdir(
                parents=True,
                exist_ok=False
            )

            limit = (
                config["application"]["max_upload_mb"]
                * 1024
                * 1024
            )

            size = 0

            logger.info(
                f"Uploading PDF: {name}"
            )

            # Save uploaded PDF
            with path.open("wb") as output:

                while data := file.file.read(1024 * 1024):

                    size += len(data)

                    if size > limit:

                        raise HTTPException(
                            status_code=413,
                            detail="PDF exceeds upload size limit"
                        )

                    output.write(data)

            if not size:

                raise HTTPException(
                    status_code=400,
                    detail="Empty PDF"
                )

            # Execute ingestion
            result = app.state.pipeline.run(path)

            logger.info(
                f"Document indexed successfully: {name}"
            )

            return {
                "success": True,
                "message": "Document indexed successfully",
                "data": result
            }

        except HTTPException:

            shutil.rmtree(
                folder,
                ignore_errors=True
            )

            raise

        except ValueError as exc:

            shutil.rmtree(
                folder,
                ignore_errors=True
            )

            logger.warning(
                "Invalid document: %s",
                exc
            )

            raise HTTPException(
                status_code=422,
                detail="Document could not be indexed"
            ) from exc

        except Exception as exc:

            shutil.rmtree(
                folder,
                ignore_errors=True
            )

            logger.exception("Ingestion failed")

            raise HTTPException(
                status_code=500,
                detail="Failed to index document"
            ) from exc

        finally:

            file.file.close()

    # Validate incoming query
    def check_query(request):

        if not request.query.strip():

            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty"
            )

        if not request.document_id.strip():

            raise HTTPException(
                status_code=400,
                detail="Document ID is required"
            )

    # Hybrid search endpoint
    @app.post("/search")
    def search(request: QueryRequest):

        check_query(request)

        try:

            matches = app.state.pipeline.search(
                request.query,
                request.document_id
            )

            results = [
                {
                    "id": match.id,
                    "score": float(match.score),
                    "metadata": match.metadata
                }
                for match in matches
            ]

            return {
                "success": True,
                "total_results": len(results),
                "results": results
            }

        except FileNotFoundError as exc:

            raise HTTPException(
                status_code=404,
                detail="Document not found"
            ) from exc

        except ValueError as exc:

            raise HTTPException(
                status_code=400,
                detail="Invalid document or index configuration"
            ) from exc

        except Exception as exc:

            logger.exception("Hybrid search failed")

            raise HTTPException(
                status_code=500,
                detail="Hybrid search failed"
            ) from exc

    # Answer generation endpoint
    @app.post("/answer")
    def answer(request: QueryRequest):

        check_query(request)

        try:

            response = app.state.answer_generator.Response(
                request.query,
                request.document_id
            )

            return response

        except FileNotFoundError as exc:

            raise HTTPException(
                status_code=404,
                detail="Document not found"
            ) from exc

        except ValueError as exc:

            raise HTTPException(
                status_code=400,
                detail="Invalid document or question"
            ) from exc

        except Exception as exc:

            logger.exception("Answer endpoint failed")

            raise HTTPException(
                status_code=500,
                detail="Failed to generate answer"
            ) from exc

    return app


app = create_app()


if __name__ == "__main__":

    import uvicorn

    config = ConfigHelper().config

    uvicorn.run(
        app,
        host=config["application"]["host"],
        port=config["application"]["port"]
    )