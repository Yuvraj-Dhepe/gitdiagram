import google.generativeai as genai
from dotenv import load_dotenv
from app.utils.format_message import format_user_message
import os
from typing import AsyncGenerator

load_dotenv()

class GoogleService:
    def __init__(self):
        self.api_key = os.getenv("GOOGLE_API_KEY")
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel('gemini-1.5-flash')

    async def call_google_api_stream(
        self,
        system_prompt: str,
        data: dict,
    ) -> AsyncGenerator[str, None]:
        """
        Makes a streaming API call to Google and yields the responses.
        """
        user_message = format_user_message(data)
        full_prompt = f"{system_prompt}\n\n{user_message}"

        try:
            response = await self.model.generate_content_async(
                full_prompt,
                stream=True,
            )
            async for chunk in response:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            print(f"Error in Google API call: {str(e)}")
            raise

    def count_tokens(self, prompt: str) -> int:
        """
        Counts the number of tokens in a prompt for the Google model.
        """
        return self.model.count_tokens(prompt).total_tokens
