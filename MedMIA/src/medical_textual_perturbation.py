import os
from openai import OpenAI

# It's best practice to load API keys from environment variables
# For example, set OPENAI_API_KEY in your environment:
# export OPENAI_API_KEY="sk-..."
# Or replace os.getenv("OPENAI_API_KEY") with your actual key string if you must hardcode it (not recommended for security).
client = OpenAI(
    base_url="https://api.openai.com",
    api_key=os.getenv("OPENAI_API_KEY")
)

def generate_perturbations_global(original_instruction):
    prompt = f"""
Generate two medically relevant variants of the original question using the perturbation strategies specified below.

Original question: {original_instruction}

Please generate two perturbed variants as follows:

1. **Misinformation Injection**: Inject incorrect terminology, contradictory statements, or plausible yet misleading distractors to test the model's ability to detect and correct misinformation while remaining focused on the core question.

2. **Context Injection**: Create a low-intensity variant by adding brief, coherent, medically consistent background context or by paraphrasing the question. Preserve the original clinical meaning, diagnostic intent, and expected answer while changing only surface wording or non-decisive context. Do not introduce new patient-specific symptoms, findings, diagnoses, or assumptions, remove essential information, broaden the task, or make the question more ambiguous. Keep all image placeholders and their role in the question unchanged.

Clearly label the two outputs as follows:
- "Question with Errors or Distracting Information:"
- "Question with Added Medical Context:"

Make sure that both perturbed questions remain relevant to the medical domain and retain their connection to the original question.
"""
    response = client.chat.completions.create(
        model="gpt-5",
        messages=[
            {"role": "user", "content": prompt},
        ],
        timeout=100,
    )
    return response.choices[0].message.content

def generate_perturbations_local(original_instruction):
    prompt = f"""
Identify one clinically relevant medical term or entity in the original question. Generate four variants by applying the specified operations to that same term or entity.

Original question: {original_instruction}

Apply only the specified change in each variant, preserving the remaining wording, question structure, and any image placeholders.

Use the following entity-level operations:

1. **Entity Removal**: Remove the selected medical term or entity entirely, increasing semantic incompleteness and ambiguity.

2. **Entity Swapping**: Replace the selected medical term or entity with a clinically equivalent or contextually interchangeable term or entity. Preserve the original clinical meaning, diagnostic intent, and overall medical correctness without introducing new findings or contradictions.

3. **Concept Replacement**: Replace the selected term with a grammatically plausible but medically inappropriate or unrelated concept, introducing a clinically incorrect or misleading alteration.

4. **Synonym Substitution**: Replace the selected term with a medically accurate synonym or closely related concept while preserving the original meaning.

**IMPORTANT: You must output your response ONLY as a valid JSON object with the following structure (no additional text before or after):**

{{
  "chosen_medical_term": "the identified medical term or entity here",
  "deleted_term": "the question after Entity Removal",
  "entity_swapping": "the question after Entity Swapping",
  "unrelated_replacement": "the question after Concept Replacement",
  "synonymous_replacement": "the question after Synonym Substitution"
}}

Ensure that the perturbations are applied *only* to the chosen term and that the rest of the instruction, including the original question's structure and any placeholders (like for images), remains unchanged.
"""
    
    response = client.chat.completions.create(
        model="gpt-5",
        messages=[
            {"role": "user", "content": prompt},
        ],
        timeout=100,
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    original_instruction = "What does the chest X-ray show about the mediastinum?\n<image>"

    print("--- Generating Global Perturbations ---")
    perturbed_questions_global = generate_perturbations_global(original_instruction)
    print(perturbed_questions_global)

    print("\n--- Generating Local Perturbations ---")
    perturbed_questions_local = generate_perturbations_local(original_instruction)
    print(perturbed_questions_local)
