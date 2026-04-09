import requests
import os
import re



all_text = ""

for file in os.listdir("books"):
    with open(f"books/{file}", "r", encoding="utf-8") as f:
        all_text += f.read() + "\n"

all_text = re.sub(r'[^a-zA-Z0-9\s.,!?;:\'\-]', '', all_text)
all_text = re.sub(r'\s+', ' ', all_text).strip()


with open("all_text.txt", "w", encoding="utf-8") as f:
    f.write(all_text)  
  