# notion_logger.py
# Goal: log every complaint classification to Notion database

import os

from notion_client import Client
from dotenv import load_dotenv

load_dotenv()

notion = Client(auth=os.getenv("NOTION_API_KEY"))
DATABASE_ID = os.getenv("NOTION_DATABASE_ID")

def log_to_notion(complaint, category, confidence, reasoning, action_taken, reference_number):
    try:
        notion.pages.create(
            parent={"database_id": DATABASE_ID},
            properties={
                "Complaint": {
                    "title": [{"text": {"content": complaint[:200]}}]
                },
                "Category": {
                    "select": {"name": category.replace("_", " ").title()}
                },
                "Confidence": {
                    "select": {"name": confidence.title()}
                },
                "Action Taken": {
                    "rich_text": [{"text": {"content": action_taken}}]
                },
                "Reference Number": {
                    "rich_text": [{"text": {"content": reference_number}}]
                },
                
            }
        )
        print(f"✅ Logged to Notion: {reference_number}")
        return True
    except Exception as e:
        print(f"❌ Notion logging failed: {e}")
        return False

# ---------- Test ----------
if __name__ == "__main__":
    success = log_to_notion(
        complaint="Test complaint — my credit card was charged twice",
        category="credit_card",
        confidence="high",
        reasoning="Duplicate charge detected on credit card",
        action_taken="Escalated to Credit Card disputes team",
        reference_number="#CRE-0001"
    )
    if success:
        print("Check your Notion database — entry should appear!")