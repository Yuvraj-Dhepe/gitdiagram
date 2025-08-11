import ollama
from dotenv import load_dotenv
from app.utils.format_message import format_user_message
import os
import json
from typing import AsyncGenerator

load_dotenv()

class OllamaService:
    def __init__(self):
        self.client = ollama.AsyncClient(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))

    async def call_ollama_api_stream(
        self,
        system_prompt: str,
        data: dict,
        model: str = "llama3",
    ) -> AsyncGenerator[str, None]:
        """
        Makes a streaming API call to Ollama and yields the responses.
        """
        user_message = format_user_message(data)

        try:
            stream = await self.client.chat(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                stream=True,
            )
            async for chunk in stream:
                if content := chunk["message"]["content"]:
                    yield content
        except Exception as e:
            print(f"Error in Ollama API call: {str(e)}")
            raise

    def count_tokens(self, prompt: str, model: str = "llama3") -> int:
        """
        Counts the number of tokens in a prompt for a given Ollama model.
        Note: This is an estimation as ollama-python does not provide a direct token counting method.
        We can approximate by encoding the text using a known tokenizer (e.g., from transformers or tiktoken),
        but this might not be perfectly accurate for all Ollama models.
        A simple word count or character count can be a fallback.
        Let's use a simple word count for now.
        """
        return len(prompt.split())
