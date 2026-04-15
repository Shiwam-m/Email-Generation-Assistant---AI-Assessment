import os
import json
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
from scenarios import scenarios
from openai import OpenAI


load_dotenv()

client = OpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=os.getenv("GITHUB_TOKEN")
)

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Hello"}]
)

print(response.choices[0].message.content)



# ==========================================
# 1. TEST DATA (10 Scenarios + Human Refs)
# ==========================================

def get_email_prompt(intent, facts, tone):
    facts_str = "- " + "\n- ".join(facts)
    return f"""
    Role: You are an expert Executive Assistant with 20 years of experience in business communication.
    Task: Write a professional email based on the following inputs.

    Inputs:
    - Intent: {intent}
    - Key Facts: 
    {facts_str}
    - Tone: {tone}

    Guidelines:
    1. Ensure every "Key Fact" is mentioned naturally.
    2. Adhere strictly to the requested tone.
    3. Include a clear Subject Line.

    Example:
    Intent: Schedule a demo
    Facts: Available Wednesday morning, Zoom link attached
    Tone: Casual
    Email:
    Subject: Quick chat?
    Hi there! I'd love to show you the platform. I'm free Wednesday morning. Zoom link is attached. See ya!

    Output:
    """


# ==========================================
# 3. CUSTOM EVALUATION METRICS
# ==========================================

def metric_fact_recall(generated_email, facts):
    """
    Metric 1: Fact Recall (Automated Python Logic)
    Logic: Checks what percentage of the input facts (keywords) appear in the output.
    """
    found = 0
    for fact in facts:
        # Simple keyword matching for this prototype
        if any(word.lower() in generated_email.lower() for word in fact.split() if len(word) > 3):
            found += 1
    return (found / len(facts)) * 100


def metric_tone_alignment(generated_email, target_tone):
    """
    Metric 2: Tone Alignment (LLM-as-a-Judge)
    Logic: Uses an LLM to score how well the email matches the target tone on a scale of 1-10.
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": f"On a scale of 1-10, how well does this email match a '{target_tone}' tone? Return ONLY the number.\n\nEmail: {generated_email}"}]
    )
    try:
        return float(response.choices[0].message.content.strip()) * 10 
    except:
        return 0.0


def metric_hallucination_check(generated_email, facts):
    """
    Metric 3: Information Integrity (LLM-as-a-Judge)
    Logic: Checks if the model added fake information not present in 'Facts' or 'Intent'.
    """
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": f"Does this email contain any specific facts NOT found in this list: {facts}? Answer 'Yes' or 'No' followed by a brief reason."}]
    )
    content = response.choices[0].message.content.lower()
    return 100 if "no" in content[:10] else 0



# ==========================================
# 4. EXECUTION AND COMPARISON
# ==========================================

def run_evaluation(model_name):
    results = []
    for sc in scenarios:
        # Generate Email
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": get_email_prompt(sc['intent'], sc['facts'], sc['tone'])}]
        )
        generated = response.choices[0].message.content

        # print(f"Generated email for: {sc['intent'][:30]}...")

        # Calculate Metrics
        m1 = metric_fact_recall(generated, sc['facts'])
        m2 = metric_tone_alignment(generated, sc['tone'])
        m3 = metric_hallucination_check(generated, sc['facts'])
        
        results.append({
            "model": model_name,
            "intent": sc['intent'],
            "fact_recall": m1,
            "tone_alignment": m2,
            "hallucination_score": m3,
            "avg_score": (m1 + m2 + m3) / 3
        })
    return results


# Compare GPT-4o-mini vs gpt-4o
data_model_a = run_evaluation("gpt-4o-mini")
data_model_b = run_evaluation("gpt-4o")


# Save -> CSV
df = pd.DataFrame(data_model_a + data_model_b)
df.to_csv("evaluation_report.csv", index=False)


print("Evaluation Complete. Report saved to evaluation_report.csv")
print(df.groupby("model")[["fact_recall", "tone_alignment", "hallucination_score", "avg_score"]].mean())
