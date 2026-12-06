from src.ai.base import BaseLLM

class GeminiProvider(BaseLLM):
    def __init__(self, key, model):
        from google import genai
        self.client = genai.Client(api_key=key)
        self.model = model
    def generate(self, prompt):
        result = self.client.models.generate_content(model=self.model, contents=prompt, config={'response_mime_type':'application/json'})
        return result.text or ''
