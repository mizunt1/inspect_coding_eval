from huggingface_hub import InferenceClient

client = InferenceClient()

response = client.chat_completion(
    model="zai-org/GLM-5.3-Flash:cheapest",
    messages=[{"role": "user", "content": "Classify this review: Great battery life!"}],
)
print(response)
