import vertexai
from vertexai.generative_models import GenerativeModel

vertexai.init(
    project="gd-gcp-gridu-genai",
    location="us-central1"
)

model = GenerativeModel("gemini-2.5-flash")

response = model.generate_content(
    "Why is the sky blue?"
)

print(response.text)