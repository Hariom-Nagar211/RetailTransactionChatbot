# Retail Transaction Chatbot

A RAG-powered chatbot that answers questions based on customer transactional data using Google Gemini.

## Features

-   **Natural Language Queries**: Ask questions like "What did Riya buy?" or "Total spend in January?".
-   **RAG Architecture**: Uses `sentence-transformers` for retrieval and `Google Gemini` (`gemini-2.0-flash`) for answer generation.
-   **Interactive UI**: Built with Streamlit, featuring metrics and interactive charts.
-   **Memory**: Remembers your last question.

## Prerequisites

-   Python 3.8+
-   Google Gemini API Key

## Installation

1.  Clone the repository or download the files.
2.  Install the required dependencies:

    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  Run the Streamlit application:

    ```bash
    streamlit run app.py
    ```

2.  **API Key Setup**:
    -   Enter your Google Gemini API Key in the sidebar.
    -   **OR** (Recommended) Open `app.py` and paste your key in the `GOOGLE_API_KEY` variable at the top (Line 7).

3.  Start chatting!

## Project Structure

-   `app.py`: Main application file.
-   `rag_engine.py`: Core logic for RAG (loading data, embeddings, retrieval).
-   `transactions.json`: Sample transactional data.
-   `requirements.txt`: List of Python dependencies.
