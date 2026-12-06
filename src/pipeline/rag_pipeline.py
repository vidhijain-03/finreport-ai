import json
from time import perf_counter

from src.pipeline.ingestion import IngestionPipeline
from src.providers.gemini_provider import GeminiProvider
from src.prompts.qa_prompt import build_qna_prompt, build_verification_prompt
from src.retrieval.reranker import FlashRankReranker
from src.utils.citation_validator import CitationValidator, not_found, parse_json


class AnswerGenerator:
    def __init__(self, logger, config, ingestion_pipeline=None, provider=None, reranker=None):
        self.logger = logger
        self.config = config
        self.pipeline = ingestion_pipeline or IngestionPipeline(logger, config)
        self.ai = provider if provider is not None else GeminiProvider(config)
        self.ranker = reranker or FlashRankReranker(config)
        self.validator = CitationValidator(config)

    def retrieve_context(self, query, document_id):
        contexts, seen = [], set()
        for match in self.pipeline.search(query, document_id):
            metadata = match.metadata or {}
            if match.id in seen or not metadata.get('text'):
                continue
            seen.add(match.id)
            contexts.append({'id':match.id,'text':metadata['text'],'page_number':int(metadata['page_number']),'file_name':metadata['file_name'],'hybrid_score':float(match.score)})
        self.logger.info('Retrieved %s unique chunks', len(contexts))
        return contexts

    def rerank_context(self, query, contexts):
        return self.ranker.rerank(query, contexts)

    def prepare_context(self, contexts):
        evidence = []
        for context in contexts:
            item = {'evidence_id':context['id'],'page_number':context['page_number'],'file_name':context['file_name'],'text':context['text']}
            if len(json.dumps(evidence+[item], ensure_ascii=False)) <= self.config['application']['max_context_chars']:
                evidence.append(item)
        return evidence

    def generate_prompt(self, query, evidence):
        return build_qna_prompt(query, evidence)

    def verify_claims(self, query, result, evidence):
        prompt = build_verification_prompt(query, result, evidence)
        verdict = parse_json(self.ai.generate(prompt))
        return verdict.get('supported') is True

    def Response(self, query, document_id):
        start = perf_counter()
        query = query.strip()

        try:
            contexts = self.retrieve_context(query, document_id)
            if not contexts:
                return not_found()
            evidence = self.prepare_context(self.rerank_context(query, contexts))
            if not evidence:
                return not_found()
            response = self.ai.generate(self.generate_prompt(query, evidence))
            result = self.validator.validate(response, evidence)
            if result['information_found'] and self.config['citation']['verify_claims']:
                if not self.verify_claims(query, result, evidence):
                    self.logger.warning('Answer rejected by support check')
                    return not_found()
            return result
        except Exception:
            self.logger.exception('Answer generation failed for document %s', document_id)
            raise
        finally:
            self.logger.info('Answer pipeline took %.2f seconds', perf_counter()-start)
