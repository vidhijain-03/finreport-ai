class GeminiProvider:
    def __init__(self, config):
        from google import genai
        from google.genai import types

        self.config = config['llm']
        settings = self.config['gemini']
        if not settings['api_key'] or not settings['model']:
            raise ValueError('Gemini API key and model are required')
        self.model = settings['model']
        self.types = types
        self.client = genai.Client(api_key=settings['api_key'])

    def generate(self, prompt):
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=self.types.GenerateContentConfig(
                temperature=self.config['temperature'],
                response_mime_type='application/json',
            ),
        )
        if not response.text:
            raise RuntimeError('Gemini returned no usable text')
        return response.text
