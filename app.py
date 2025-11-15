import os
from agno.agent import Agent, RunOutput
from agno.models.openai import OpenAIChat 
from dotenv import load_dotenv
from agno.tools import tool 
from simple_salesforce import Salesforce
import streamlit as st
from agno.memory import MemoryManager
from agno.db.sqlite import SqliteDb


load_dotenv(override=True)
db = SqliteDb(db_file="agno.db")

memory_manager = MemoryManager(
    db=db,
    # Select the model used for memory creation and updates. If unset, the default model of the Agent is used.
    model=OpenAIChat(id="gpt-5-mini"),
    # You can also provide additional instructions
    additional_instructions="Don't store the user's real name",
)

# ------------------ Salesforce Connection ------------------
def get_salesforce_client():
    return Salesforce(
        username=os.getenv("SALESFORCE_USERNAME"),
        password=os.getenv("SALESFORCE_PASSWORD"),
        security_token=os.getenv("SALESFORCE_SECURITY_TOKEN"),
        domain='login'  # Use 'test' for sandbox
    )

# ------------------ Tools ------------------

@tool
def query_salesforce_data(soql_query: str):
    """Run a SOQL query and return results as list of dicts"""
    sf = get_salesforce_client()
    result = sf.query_all(soql_query)
    records = result.get('records', [])
    for rec in records:
        rec.pop('attributes', None)
    return records


@tool
def create_salesforce_data(objectName: str, input_data: dict):
    """Create a record in Salesforce and return the created record ID"""
    sf = get_salesforce_client()
    try:
        obj = getattr(sf, objectName)  # ✅ dynamic access
    except AttributeError:
        return f"Object '{objectName}' not found in Salesforce."

    result = obj.create(input_data)  # ✅ FIXED
    return {"id": result.get("id"), "success": result.get("success")}

# ------------------ Agent Setup ------------------

salesforce_agent = Agent(
    model=OpenAIChat(id="gpt-5", api_key=os.getenv("OPENAI_API_KEY")),
    tools=[query_salesforce_data, create_salesforce_data],
    instructions=(
        "You are a Salesforce expert agent. You can query and create data in Salesforce "
        "using SOQL queries and data dictionaries. Use the provided tools to interact "
        "with Salesforce accurately."
    ),
    enable_user_memories=True,
    db=db
)

# ------------------ Streamlit UI ------------------

st.title("🤖 Salesforce Agent")

question = st.chat_input("Enter your question (e.g., create Account or query data):")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        response: RunOutput = salesforce_agent.run(question)
        st.write(response.content)
