import subprocess
import json

PROMPT_TEMPLATE = """Using the provided document passages, answer the user's question succinctly.
Cite relevant sections inline. If the answer is not present, respond with "I don't know."

Passages:
{passages}

Question:
{question}

Answer (concise, cited):
"""

def synthesize_answer_llama2(query, retrieved_passages, model="llama2", max_tokens=300, temperature=0.1):
    passages_text = "\n\n---\n\n".join([p["text"] for p in retrieved_passages])
    prompt = PROMPT_TEMPLATE.format(passages=passages_text, question=query)

    cmd = ["ollama", "run", model, "--json"]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    stdout, _ = process.communicate(prompt)

    # Ollama streams multiple JSON lines; collect and return final response
    lines = [json.loads(line) for line in stdout.strip().splitlines() if line.strip()]
    if not lines:
        return "Error: no response from LLaMA 2."
    final = lines[-1].get("response", "")
    return final.strip()
