import os
import json
import google.generativeai as genai
from dotenv import load_dotenv
from typing import Optional, Type, Any
from pydantic import BaseModel

# Load env variables to get GEMINI_API_KEY
load_dotenv()

class GeminiClient:
    def __init__(self, model_name: str = "gemini-1.5-flash"):
        self.model_name = model_name
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is not set. Please check your .env file.")
        genai.configure(api_key=api_key)

    def generate_text(
        self, 
        prompt: str, 
        system_instruction: Optional[str] = None, 
        temperature: float = 0.0
    ) -> str:
        """
        Generates text using the Gemini API.
        """
        try:
            generation_config = genai.types.GenerationConfig(
                temperature=temperature
            )
            model = genai.GenerativeModel(
                model_name=self.model_name,
                system_instruction=system_instruction
            )
            response = model.generate_content(
                prompt,
                generation_config=generation_config
            )
            return response.text
        except Exception as e:
            print(f"Error calling Gemini generate_text: {e}")
            raise

    def generate_structured(
        self, 
        prompt: str, 
        response_schema: Type[BaseModel],
        system_instruction: Optional[str] = None, 
        temperature: float = 0.0
    ) -> Any:
        """
        Generates a structured output matching the provided Pydantic model.
        Leverages Gemini's native JSON schema enforcement.
        """
        try:
            generation_config = genai.types.GenerationConfig(
                temperature=temperature,
                response_mime_type="application/json",
                response_schema=response_schema
            )
            model = genai.GenerativeModel(
                model_name=self.model_name,
                system_instruction=system_instruction
            )
            response = model.generate_content(
                prompt,
                generation_config=generation_config
            )
            
            # The output is guaranteed to be valid JSON matching the schema
            parsed_data = json.loads(response.text)
            # Reconstruct and validate using the Pydantic class
            return response_schema.model_validate(parsed_data)
        except Exception as e:
            print(f"Error calling Gemini generate_structured: {e}")
            # If parsing fails or generation fails, re-raise
            raise

# Quick verification if run directly
if __name__ == "__main__":
    try:
        client = GeminiClient()
        
        # Test 1: Simple text generation
        res_text = client.generate_text("Say hello in Spanish.", temperature=0.7)
        print(f"Simple Text Output: {res_text.strip()}")
        
        # Test 2: Structured JSON generation
        class CapitalInfo(BaseModel):
            country: str
            capital: str
            population_millions: float
            languages: list[str]

        res_struct = client.generate_structured(
            prompt="Give me information about France.",
            response_schema=CapitalInfo,
            system_instruction="You are a helpful geography expert."
        )
        print("\nStructured Output Success:")
        print(res_struct)
        print(f"Country: {res_struct.country}")
        print(f"Capital: {res_struct.capital}")
        print(f"Population: {res_struct.population_millions}M")
        print(f"Languages: {res_struct.languages}")
        
    except Exception as e:
        print(f"Failed verification: {e}")
