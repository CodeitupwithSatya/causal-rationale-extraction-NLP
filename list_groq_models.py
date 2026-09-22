from groq import Groq
import os

try:
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    models = client.models.list()
    
    print("\nYour account has access to these models:")
    for m in models.data:
        print(f"  - {m.id}")
        
except Exception as e:
    print(f"Failed to fetch models: {e}")