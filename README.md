# Document Summarizer & Analyzer

A multi-step AI workflow that chains two LLM tasks together: first summarizing a document, then analyzing the summary. Built with LangChain and Streamlit.


## Workflow Diagram

```mermaid
flowchart LR
    A[PDF/TXT Upload] --> B[Load Document]
    B --> C[Summary Chain<br>LLM Call #1]
    C --> D[Analysis Chain<br>LLM Call #2]
    D --> E[Display Results]
```


## Requirements

Install the dependencies:

```
pip install streamlit langchain langchain-openai langchain-community pypdf 
```
You will also need an OpenAI API key. Get one at https://platform.openai.com/api-keys



## How to Run

1. Open `document_analyzer.py` and replace the placeholder with your OpenAI API key:

```python
OPENAI_API_KEY = "your-openai-api-key-here"
```

2. Run the application from the command line:

```
streamlit run document_analyzer.py
```

The app will open a local host in your browser.


## How It Works

The application uses LangChain Expression Language (LCEL) to chain multiple AI tasks together.

1. **Document Upload** - User uploads a PDF or TXT file through the Streamlit interface
2. **Document Loading** - PyPDFLoader or TextLoader extracts the text content from the file
3. **Summarization Chain** - The first LLM call takes the raw document and generates a comprehensive summary using a ChatPromptTemplate
4. **Analysis Chain** - The second LLM call takes the summary (output from step 3) and performs detailed analysis including themes, arguments, tone, audience, strengths and gaps
5. **Output Display** - Both the summary and analysis are displayed side-by-side for easy comparison

