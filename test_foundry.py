
import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env
load_dotenv()

# Read Foundry configuration
endpoint = os.getenv("FOUNDRY_ENDPOINT")
api_key = os.getenv("FOUNDRY_API_KEY")
deployment = os.getenv("FOUNDRY_DEPLOYMENT_NAME")

# Validate configuration
if not all([endpoint, api_key, deployment]):
    raise ValueError("Missing Foundry configuration in .env")

# Create Azure AI Foundry client
client = OpenAI(
    api_key=api_key,
    base_url=endpoint
)

# Send a test request
response = client.responses.create(
    model=deployment,
    input="Explain student retention in simple English."
)

print("Azure AI Foundry connection successful!")
print(response.output_text)
