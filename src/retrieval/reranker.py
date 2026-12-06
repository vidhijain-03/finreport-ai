import re
from pathlib import Path
from threading import Lock
from flashrank import Ranker, RerankRequest

class FlashRankReranker:
    def __init__(self, config, project_root=None, ranker=None, request_factory=None):
        self.config = config['reranker']
        root = Path(project_root or Path(__file__).resolve().parents[2])
        if ranker is None:
            
            ranker = Ranker(model_name=self.config['model_name'], cache_dir=str(root / self.config['cache_dir']), max_length=self.config['max_length'])
            request_factory = RerankRequest
        self.ranker = ranker
        self.request_factory = request_factory
        self.lock = Lock()

    def rerank(self, query, contexts):

        if not contexts:
            return []

        passages = [
            {
                "id": context["id"],
                "text": context["text"]
            }
            for context in contexts
        ]

        originals = {
            context["id"]: context
            for context in contexts
        }

        rerankrequest = RerankRequest(
            query=query,
            passages=passages
        )

        with self.lock:
            results = self.ranker.rerank(rerankrequest)

        evidence = []

        for item in results[:self.config["top_k"]]:

            original = originals[item["id"]]

            evidence.append({
                **original,
                "rerank_score": float(item["score"])
            })

        return evidence
