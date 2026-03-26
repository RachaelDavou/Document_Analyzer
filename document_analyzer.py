import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader, TextLoader
import os
import tempfile


OPENAI_API_KEY = "your-openai-api-key-here"

st.set_page_config(page_title="Document Analyzer", layout="wide")


# Initialize LLM
@st.cache_resource
def get_llm():
    return ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.3,
        api_key=OPENAI_API_KEY
    )


# Load document from uploaded file
def load_document(uploaded_file):
    # Save uploaded file to temp location
    with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    
    # Load based on file type
    if uploaded_file.name.endswith(".pdf"):
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()
        content = "\n\n".join([page.page_content for page in pages])
    else:
        loader = TextLoader(tmp_path)
        docs = loader.load()
        content = docs[0].page_content
    
    # Clean up temp file
    os.unlink(tmp_path)
    
    return content


# Step 1: Summarization chain
def create_summary_chain(llm):
    summary_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert summarizer. Create a clear and comprehensive summary of the document provided. Focus on the main ideas, key arguments, and important details."),
        ("user", "Please summarize the following document:\n\n{document}")
    ])
    
    # LCEL chain: prompt | llm | output parser
    chain = summary_prompt | llm | StrOutputParser()
    return chain


# Step 2: Analysis chain
def create_analysis_chain(llm):
    analysis_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert document analyst. Based on the summary provided, perform a detailed analysis including:

1. **Key Themes**: Identify 3-5 main themes or topics
2. **Main Arguments**: List the central arguments or points made
3. **Tone & Sentiment**: Describe the overall tone (formal, informal, persuasive, informative, etc.)
4. **Target Audience**: Who is this document intended for?
5. **Strengths**: What does the document do well?
6. **Potential Gaps**: What might be missing or could be improved?

Format your response with clear headings for each section."""),
        ("user", "Analyze this document summary:\n\n{summary}")
    ])
    
    chain = analysis_prompt | llm | StrOutputParser()
    return chain


# Main UI
st.title("Document Summarizer & Analyzer")
st.caption("A multi-step AI workflow that summarizes and analyzes documents")

st.divider()

# File upload
uploaded_file = st.file_uploader(
    "Upload a document to analyze",
    type=["pdf", "txt"],
    help="Supported formats: PDF, TXT"
)

if uploaded_file:
    # Show file info
    st.info(f"📎 Uploaded: **{uploaded_file.name}** ({uploaded_file.size / 1024:.1f} KB)")
    
    # Process button
    if st.button("Run Analysis Pipeline", use_container_width=True):
        llm = get_llm()
        
        with st.status("Running multi-step analysis...", expanded=True) as status:
            # Step 1: Load document
            st.write("Loading document...")
            try:
                content = load_document(uploaded_file)
            except Exception as e:
                st.error(f"Error loading document: {e}")
                st.stop()
            
            # Truncate if too long
            max_chars = 15000
            if len(content) > max_chars:
                content = content[:max_chars]
                st.write(f"Truncated to {max_chars} characters for processing")
            
            # Step 2: Summarize
            st.write("Step 1: Generating summary...")
            summary_chain = create_summary_chain(llm)
            summary = summary_chain.invoke({"document": content})
            st.write("✓ Summary complete")
            
            # Step 3: Analyze
            st.write("Step 2: Analyzing summary...")
            analysis_chain = create_analysis_chain(llm)
            analysis = analysis_chain.invoke({"summary": summary})
            st.write("✓ Analysis complete")
            
            status.update(label="Pipeline complete!", state="complete")
        
        # Display results side by side
        st.divider()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Summary")
            st.markdown(summary)
        
        with col2:
            st.subheader("Analysis")
            st.markdown(analysis)
        
        # Show the chain flow
        with st.expander("View Chain Details"):
            st.markdown("**Chain 1: Summary Chain**")
            st.markdown("**Chain 2: Analysis Chain**")
            st.markdown("**Data Flow**")
            st.markdown("`Document` → `[Summary Chain]` → `Summary` → `[Analysis Chain]` → `Analysis`")

else:
    st.info("👆 Upload a PDF or TXT file to get started")
    
    # Sample use cases
    st.markdown("### Example Use Cases")
    st.markdown("""
    - **Research Papers**: Get a quick summary and identify key themes
    - **Business Reports**: Extract main points and assess tone
    - **Legal Documents**: Understand key arguments and potential gaps
    - **Articles & Essays**: Analyze structure and target audience
    """)