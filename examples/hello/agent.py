"""Minimal agent: asks the served model one question and writes the answer to answer.txt."""

import json
import os
import urllib.request

body = {
    "model": os.environ["MODEL_NAME"],
    "messages": [{"role": "user", "content": "Reply with only the number: what is 6 * 7?"}],
    "temperature": 0,
    "max_tokens": 16,
}
request = urllib.request.Request(
    os.environ["OPENAI_BASE_URL"].rstrip("/") + "/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("OPENAI_API_KEY", "")},
)
with urllib.request.urlopen(request, timeout=120) as response:
    answer = json.load(response)["choices"][0]["message"]["content"]
with open("answer.txt", "w", encoding="utf-8") as out:
    out.write(answer)
