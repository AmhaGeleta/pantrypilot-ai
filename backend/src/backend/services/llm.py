from openai import OpenAI
import os

client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"]
)


def generate_response(prompt: str):
    response = client.responses.create(
        model="YOUR_SUPPORTED_MODEL",
        input=prompt
    )

    return response.output_text