import json
import pandas as pd

from llm import ask

# Load insurance claims
df = pd.read_csv("insurance_claims.csv")

results = []

for _, row in df.iterrows():

    claim_id = row["claim_id"]
    description = row["description"]

    prompt = f"""
You are an AI system that reviews insurance claim reports.

Read the claim description provided below and identify:

1. The category of claim
2. The emotional tone of the claimant
3. Whether the claimant refers to legal involvement or legal action

Classification Guidelines:

Claim category must be one of:
- motor
- property
- liability

Tone must be one of:
- calm
- frustrated
- urgent

Legal action field must be:
- yes
- no

Respond only with valid JSON using this structure:

{{
    "claim_type": "",
    "tone": "",
    "legal_action_mentioned": ""
}}

Insurance Claim:
"{description}"
"""

    # Prompt sent to LLM
    response = ask([
        {"role": "system", "content": "You are a P&C insurance claim classifier."},
        {"role": "user", "content": prompt},
    ])

    # Extract model response
    content = response.choices[0].message.content.strip()

    # Remove markdown formatting if present
    content = content.replace("```json", "").replace("```", "").strip()

    try:
        parsed = json.loads(content)

        result = {
            "claim_id": int(claim_id),
            "description": description,
            "claim_type": parsed["claim_type"],
            "tone": parsed["tone"],
            "legal_action_mentioned": parsed["legal_action_mentioned"],
            "provider_used": response.model,
        }

        results.append(result)

        print(f"Processed Claim {claim_id}")

    except Exception as e:
        print(f"Error processing claim {claim_id}: {e}")
        print("Raw response:", content)

# Save results to JSON file
with open("results.json", "w") as f:
    json.dump(results, f, indent=4)

print("\nClassification completed.")
print("Results saved to results.json")