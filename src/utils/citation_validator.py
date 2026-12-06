import json

NOT_FOUND = 'Information not found in the provided document'


def not_found():
    return {'answer': NOT_FOUND, 'information_found':False, 'citations':[]}


def parse_json(response):
    if not isinstance(response, str):
        raise RuntimeError('Invalid provider response')
    text = response.strip()
    if text.startswith('```') and text.endswith('```'):
        text = '\n'.join(text.splitlines()[1:-1])
    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RuntimeError('Provider returned invalid JSON') from exc
    if not isinstance(result, dict):
        raise RuntimeError('Provider returned an invalid object')
    return result


class CitationValidator:
    def __init__(self, config):
        self.config = config['citation']

    def validate(self, response, evidence):
        """Reject unknown IDs and any quote not literally present in the supplied evidence."""
        output = parse_json(response)
        if output.get('information_found') is False:
            return not_found()
        claims = output.get('claims')
        if output.get('information_found') is not True or not isinstance(claims, list) or not 1 <= len(claims) <= self.config['max_claims']:
            return not_found()
        sources = {item['evidence_id']:item for item in evidence}
        citations, answer, seen = [], [], {}
        for claim in claims:
            if not isinstance(claim, dict):
                return not_found()
            statement, refs = claim.get('text'), claim.get('citations')
            if not isinstance(statement, str) or not statement.strip() or not isinstance(refs, list) or not refs:
                return not_found()
            markers = []
            for ref in refs:
                if not isinstance(ref, dict):
                    return not_found()
                key, quote = ref.get('evidence_id'), ref.get('excerpt')
                if not isinstance(key, str) or key not in sources or not isinstance(quote, str) or not quote.strip() or len(quote) > self.config['max_quote_chars'] or quote not in sources[key]['text']:
                    return not_found()
                pair = (key, quote)
                if pair not in seen:
                    number = len(citations)+1
                    seen[pair] = number
                    source = sources[key]
                    citations.append({'number':number,'evidence_id':key,'page_number':source['page_number'],'file_name':source['file_name'],'excerpt':quote})
                marker = f'[{seen[pair]}]'
                if marker not in markers:
                    markers.append(marker)
            answer.append(statement.strip()+' '+''.join(markers))
        return {'answer':'\n\n'.join(answer),'information_found':True,'citations':citations}
