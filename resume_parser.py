import pdfplumber as pdf
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch, json
import os

model = "stabilityai/stablelm-base-alpha-7b"

tokenizer = AutoTokenizer.from_pretrained(model)
model = AutoModelForCausalLM.from_pretrained(
    model,
    device_map="auto",
    dtype=torch.float16,
    offload_folder="./offload"
)

def extract_text_from_pdf(file_path):
    resume_contents = ""
    with pdf.open(file_path) as f:
        for page in f.pages:
            resume_contents += page.extract_text()

    return resume_contents

def resume_json(resume_text):
    prompt = f"""
        You are converting resume text into structured JSON.

        Rules:
        - Use ONLY information present in the resume
        - Do NOT invent companies, links, or skills
        - If a field is missing, use null
        - Output VALID JSON ONLY
        - Follow the schema EXACTLY

        Schema:
        {{
        "industry_experience": [
            {{
            "company": "",
            "designation": "",
            "bullet_points": {{}}
            }}
        ],
        "projects": [
            {{
            "project_name": "",
            "description": "",
            "link": null
            }}
        ],
        "certifications": [
            {{
            "name": "",
            "link": null
            }}
        ],
        "skills": [
            {{
            "type": "",
            "items": []
            }}
        ]
        }}

        Resume Text:
        \"\"\"
        {resume_text}
        \"\"\"
        """
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=1200)

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    try:
        return json.loads(response)
    except json.JSONDecodeError:
        print("Failed to parse JSON response.")
        return None

def save_json(data, filename):
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    print(f"JSON data saved to {filename}")

if __name__ == "__main__":
    file_path = "/Users/rejonasusan/Desktop/placements/resumes/Rejona_Susan_resume.pdf"
    output_file = "resume.json"

    resume = extract_text_from_pdf(file_path)
    resume_data = resume_json(resume)
    if resume_data:
        save_json(resume_data, output_file)

    

    