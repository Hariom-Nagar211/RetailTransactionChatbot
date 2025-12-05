import streamlit as st
import pandas as pd
from rag_engine import RAGEngine

# --- CONFIGURATION ---
# PASTE YOUR API KEY HERE
GOOGLE_API_KEY = "AIzaSyA-ZZLUG09hMZUZFRjU-sXpVHtmBrO6004" 
# ---------------------

# Page Config
st.set_page_config(page_title="Retail RAG Chatbot", layout="wide")

# Initialize RAG Engine
@st.cache_resource
def get_rag_engine():
    engine = RAGEngine()
    engine.load_and_process_data('transactions.json')
    engine.create_embeddings()
    return engine

rag_engine = get_rag_engine()

# Sidebar Configuration
st.sidebar.title("Configuration")
if GOOGLE_API_KEY:
    api_key = GOOGLE_API_KEY
    st.sidebar.success("API Key loaded from code.")
else:
    api_key = st.sidebar.text_input("Enter Google Gemini API Key", type="password")

# Main Interface
st.title("🛍️ Retail Transaction Chatbot")

# Metrics & Charts
df = rag_engine.get_dataframe()
if not df.empty:
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.to_period('M').astype(str)
    
    # Metrics
    col1, col2, col3 = st.columns(3)
    total_spend = df['amount'].sum()
    total_transactions = len(df)
    unique_customers = df['customer'].nunique()
    
    col1.metric("Total Spend", f"₹{total_spend:,}")
    col2.metric("Total Transactions", total_transactions)
    col3.metric("Unique Customers", unique_customers)
    
    # Interactive Chart
    st.subheader("Monthly Spending Trend")
    monthly_spend = df.groupby('month')['amount'].sum().reset_index()
    st.bar_chart(monthly_spend, x='month', y='amount', color='#4CAF50')
    
    # Prepare Data Summary for LLM
    data_summary = f"Total Spend: {total_spend}, Total Transactions: {total_transactions}. Date range: {df['date'].min().date()} to {df['date'].max().date()}."
else:
    data_summary = "No data available."

# Session State for Chat History
if "messages" not in st.session_state:
    st.session_state.messages = []

# Bonus: Memory - Show last question
if "last_question" not in st.session_state:
    st.session_state.last_question = None

if st.sidebar.button("Show my last question"):
    if st.session_state.last_question:
        st.sidebar.info(f"Last Question: {st.session_state.last_question}")
    else:
        st.sidebar.warning("No questions asked yet.")

# Chat Interface
st.divider()
st.subheader("Chat with your Data")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask about transactions (e.g., 'What did Riya buy?', 'Highest spend?')"):
    # Update last question
    st.session_state.last_question = prompt
    
    # Display user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    if not api_key:
        response = "Please enter an API Key in the sidebar or code to proceed."
    else:
        with st.spinner("Thinking..."):
            # Retrieve context
            relevant_texts = rag_engine.retrieve_transactions(prompt)
            
            # Generate answer
            response = rag_engine.generate_answer(prompt, relevant_texts, api_key, data_summary)

    # Display assistant message
    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.markdown(response)
