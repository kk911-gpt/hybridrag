# evaluate.py
# Goal: measure how accurate ComplaintIQ is on known test cases

import os
import json
import pandas as pd
import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from pydantic import BaseModel, Field
from typing import Literal
from dotenv import load_dotenv

load_dotenv()

os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGCHAIN_TRACING_V2", "false")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "ComplaintIQ")

# ---------- Pydantic ----------
class ClassificationOutput(BaseModel):
    category: Literal["credit_card", "retail_banking", "credit_reporting", "mortgages_and_loans", "debt_collection"]
    confidence: Literal["high", "medium", "low"]
    reasoning: str = Field(description="One sentence explaining the classification")

# ---------- Test dataset ----------
# 10 complaints per category = 50 total
# These are held-out complaints the system has never seen
TEST_CASES = [
    # credit_card (10)
    {"complaint": "My credit card was charged twice for the same purchase at a restaurant", "expected": "credit_card"},
    {"complaint": "I want to dispute a fraudulent charge on my Visa credit card", "expected": "credit_card"},
    {"complaint": "My credit card interest rate was raised without any prior notice", "expected": "credit_card"},
    {"complaint": "I was charged a late fee even though I paid my credit card on time", "expected": "credit_card"},
    {"complaint": "Someone used my credit card number to make unauthorized purchases online", "expected": "credit_card"},
    {"complaint": "My credit card reward points disappeared without any explanation", "expected": "credit_card"},
    {"complaint": "I was denied a credit card despite having an excellent credit score", "expected": "credit_card"},
    {"complaint": "My credit card limit was reduced suddenly without any warning", "expected": "credit_card"},
    {"complaint": "I never received my new credit card but was charged an annual fee", "expected": "credit_card"},
    {"complaint": "The credit card company charged me a foreign transaction fee on a domestic purchase", "expected": "credit_card"},

    # retail_banking (10)
    {"complaint": "My bank account was charged an overdraft fee even though I had sufficient funds", "expected": "retail_banking"},
    {"complaint": "Someone made unauthorized withdrawals from my checking account", "expected": "retail_banking"},
    {"complaint": "My bank froze my account without giving me any explanation", "expected": "retail_banking"},
    {"complaint": "I was charged excessive monthly maintenance fees on my savings account", "expected": "retail_banking"},
    {"complaint": "My direct deposit was not credited to my account on time", "expected": "retail_banking"},
    {"complaint": "The bank charged me ATM fees even though I used an in-network ATM", "expected": "retail_banking"},
    {"complaint": "My bank closed my account without any prior notice or explanation", "expected": "retail_banking"},
    {"complaint": "I cannot access my online banking account and the bank is not helping", "expected": "retail_banking"},
    {"complaint": "My bank charged me a fee for depositing a check that bounced", "expected": "retail_banking"},
    {"complaint": "The bank made an error and deposited someone else's money into my account then took it back", "expected": "retail_banking"},

    # credit_reporting (10)
    {"complaint": "There is a debt on my credit report that does not belong to me", "expected": "credit_reporting"},
    {"complaint": "My credit report shows a late payment that I never made", "expected": "credit_reporting"},
    {"complaint": "An account I closed years ago is still showing as open on my credit report", "expected": "credit_reporting"},
    {"complaint": "My credit score dropped significantly for no apparent reason", "expected": "credit_reporting"},
    {"complaint": "I found a fraudulent account opened in my name on my credit report", "expected": "credit_reporting"},
    {"complaint": "The credit bureau is not responding to my dispute about incorrect information", "expected": "credit_reporting"},
    {"complaint": "My credit report shows a bankruptcy that was discharged years ago", "expected": "credit_reporting"},
    {"complaint": "A paid off loan is still showing as outstanding on my credit report", "expected": "credit_reporting"},
    {"complaint": "My personal information on my credit report is incorrect", "expected": "credit_reporting"},
    {"complaint": "The same debt is appearing multiple times on my credit report", "expected": "credit_reporting"},

    # mortgages_and_loans (10)
    {"complaint": "My mortgage servicer applied my payment to the wrong account", "expected": "mortgages_and_loans"},
    {"complaint": "I was charged excessive fees during my mortgage closing process", "expected": "mortgages_and_loans"},
    {"complaint": "My loan servicer is not processing my loan modification request", "expected": "mortgages_and_loans"},
    {"complaint": "My mortgage payment increased significantly without any prior notice", "expected": "mortgages_and_loans"},
    {"complaint": "I am being threatened with foreclosure even though I am current on payments", "expected": "mortgages_and_loans"},
    {"complaint": "My student loan servicer lost my payment and reported me as delinquent", "expected": "mortgages_and_loans"},
    {"complaint": "The interest rate on my adjustable mortgage changed incorrectly", "expected": "mortgages_and_loans"},
    {"complaint": "My loan servicer is not providing me with a payoff statement", "expected": "mortgages_and_loans"},
    {"complaint": "I was denied a mortgage refinance despite qualifying for lower rates", "expected": "mortgages_and_loans"},
    {"complaint": "My escrow account has a shortage and the bank refuses to explain why", "expected": "mortgages_and_loans"},

    # debt_collection (10)
    {"complaint": "A debt collector keeps calling me multiple times a day harassing me", "expected": "debt_collection"},
    {"complaint": "I am being collected for a debt that is past the statute of limitations", "expected": "debt_collection"},
    {"complaint": "A debt collector is threatening to sue me for a debt I do not owe", "expected": "debt_collection"},
    {"complaint": "I sent a cease and desist letter but the debt collector keeps calling", "expected": "debt_collection"},
    {"complaint": "A collection agency reported a debt to my credit report without notifying me", "expected": "debt_collection"},
    {"complaint": "The debt collector is contacting my employer about my personal debt", "expected": "debt_collection"},
    {"complaint": "I am being collected for medical debt that was already paid by my insurance", "expected": "debt_collection"},
    {"complaint": "A debt collector is using abusive language and threatening me", "expected": "debt_collection"},
    {"complaint": "I requested debt validation but the collector never provided documentation", "expected": "debt_collection"},
    {"complaint": "A debt collector is calling my family members about my personal debt", "expected": "debt_collection"},
]

# ---------- Load resources ----------
print("Loading resources...")
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
client = chromadb.PersistentClient(path="./chromadb_store")
collection = client.get_collection("complaints")

df = pd.read_csv("data/complaints_processed.csv")
df = df[["narrative", "product"]].dropna()
df.columns = ["complaint", "category"]
df = df.drop_duplicates(subset="complaint")

balanced_parts = []
for cat in df["category"].unique():
    cat_df = df[df["category"] == cat]
    sampled = cat_df.sample(min(len(cat_df), 3000), random_state=42)
    balanced_parts.append(sampled)
df_balanced = pd.concat(balanced_parts).reset_index(drop=True)
complaints = df_balanced["complaint"].tolist()
categories = df_balanced["category"].tolist()
tokenized = [c.lower().split() for c in complaints]
bm25 = BM25Okapi(tokenized)

llm = ChatGroq(model="qwen/qwen3.6-27b", groq_api_key=os.getenv("GROQ_API_KEY"))
structured_llm = llm.with_structured_output(ClassificationOutput)
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
print("Resources loaded!")

# ---------- Pipeline functions ----------
def hybrid_search(query, k=10):
    query_vector = embedding_model.embed_query(query)
    chroma_results = collection.query(
        query_embeddings=[query_vector],
        n_results=k * 2
    )
    semantic_scores = {}
    for i, doc in enumerate(chroma_results["documents"][0]):
        distance = chroma_results["distances"][0][i]
        semantic_scores[doc] = 1 / (1 + distance)

    bm25_raw = bm25.get_scores(query.lower().split())
    bm25_max = max(bm25_raw) if max(bm25_raw) > 0 else 1

    combined = {}
    for i, complaint in enumerate(complaints):
        bm25_score = bm25_raw[i] / bm25_max
        semantic_score = semantic_scores.get(complaint, 0)
        combined[complaint] = 0.5 * semantic_score + 0.5 * bm25_score

    top_complaints = sorted(combined, key=combined.get, reverse=True)[:k]
    return [{"complaint": c, "category": categories[complaints.index(c)]} for c in top_complaints]

def rerank_results(query, candidates, top_k=3):
    pairs = [[query, c["complaint"]] for c in candidates]
    scores = reranker.predict(pairs)
    for i, candidate in enumerate(candidates):
        candidate["rerank_score"] = float(scores[i])
    return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:top_k]

def classify(query):
    candidates = hybrid_search(query, k=10)
    top_results = rerank_results(query, candidates, top_k=3)

    context = ""
    for r in top_results:
        context += f"- Complaint: {r['complaint'][:150]}\n  Category: {r['category']}\n\n"

    prompt = f"""You are a financial complaint classifier.
Here are similar complaints:
{context}
Classify: {query}
Choose from: credit_card, retail_banking, credit_reporting, mortgages_and_loans, debt_collection"""

    result = structured_llm.invoke(prompt)
    return result.category, result.confidence

# ---------- Run evaluation ----------
print(f"\nRunning evaluation on {len(TEST_CASES)} test cases...")
print("="*60)

results = []
correct = 0

for i, test in enumerate(TEST_CASES):
    predicted, confidence = classify(test["complaint"])
    is_correct = predicted == test["expected"]
    if is_correct:
        correct += 1

    results.append({
        "complaint": test["complaint"],
        "expected": test["expected"],
        "predicted": predicted,
        "confidence": confidence,
        "correct": is_correct
    })

    status = "✅" if is_correct else "❌"
    print(f"{status} [{i+1}/50] Expected: {test['expected']} | Got: {predicted}")

# ---------- Summary ----------
accuracy = correct / len(TEST_CASES) * 100
print("\n" + "="*60)
print(f"OVERALL ACCURACY: {correct}/{len(TEST_CASES)} = {accuracy:.1f}%")
print("="*60)

# Per category accuracy
print("\nPer category breakdown:")
categories_list = ["credit_card", "retail_banking", "credit_reporting", "mortgages_and_loans", "debt_collection"]
for cat in categories_list:
    cat_results = [r for r in results if r["expected"] == cat]
    cat_correct = sum(1 for r in cat_results if r["correct"])
    print(f"  {cat}: {cat_correct}/{len(cat_results)} = {cat_correct/len(cat_results)*100:.0f}%")

# Save results
with open("data/eval_results.json", "w") as f:
    json.dump({
        "accuracy": accuracy,
        "correct": correct,
        "total": len(TEST_CASES),
        "results": results
    }, f, indent=2)

print("\nResults saved to data/eval_results.json")