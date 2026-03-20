import streamlit as st
import os
import cv2
import tempfile
from chip_flow import detect_chip, crop_image, perform_ocr, download_datasheet

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

st.set_page_config(page_title="AI Chip Analyzer", layout="wide")

# ==========================================
# RAG Setup Helper
# ==========================================
@st.cache_resource(show_spinner="Indexing Datasheet into Vector DB...")
def initialize_rag(pdf_path, openai_api_key):
    try:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents(docs)
        
        vectorstore = Chroma.from_documents(
            documents=splits, 
            embedding=OpenAIEmbeddings(api_key=openai_api_key)
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0, api_key=openai_api_key)
        
        system_prompt = (
            "You are an expert electrical engineer assistant.\n"
            "Use the following provided context from a datasheet to answer the user's question.\n"
            "If you don't know the answer based on the context, just say that you don't know.\n\n"
            "Context: {context}"
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("human", "{input}"),
        ])
        question_answer_chain = create_stuff_documents_chain(llm, prompt)
        return create_retrieval_chain(retriever, question_answer_chain)

    except Exception as e:
        st.error(f"Error initializing RAG: {e}")
        return None

# ==========================================
# Streamlit UI
# ==========================================
st.title("🔌 AI Chip Analyzer Dashboard")
st.markdown("Upload a photo of an electronic chip. The app will detect the chip, read its ID, fetch the datasheet, and let you ask questions about it!")

# API Keys
with st.sidebar:
    st.header("Settings")
    openai_api_key = st.text_input("OpenAI API Key (Required)", type="password")
    roboflow_key = st.text_input("Roboflow API Key", value="ecYa4IFHUjrETwhVFvJJ")

uploaded_file = st.file_uploader("Upload Chip Image", type=["jpg", "jpeg", "png"])

if uploaded_file and openai_api_key:
    # Save the uploaded file to a temporary location
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_img:
        tmp_img.write(uploaded_file.getvalue())
        tmp_image_path = tmp_img.name
        
    st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
    
    # Process Flow
    if st.button("Analyze Chip"):
        with st.status("Analyzing...", expanded=True) as status:
            # 1. Detect Chip
            st.write("🔍 Running Object Detection...")
            bbox = detect_chip(tmp_image_path, api_key=roboflow_key)
            
            if not bbox:
                st.error("Could not detect the chip in the image.")
                status.update(label="Detection failed", state="error")
            else:
                st.success(f"Chip detected at coordinates: {bbox}")
                
                # 2. Crop & OCR
                st.write("✂️ Cropping and extracting text...")
                cropped_img = crop_image(tmp_image_path, bbox)
                
                if cropped_img is not None:
                    # Display the cropped image
                    st.image(cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB), caption="Detected Chip Area", width=300)
                    chip_id = perform_ocr(cropped_img)
                    st.success(f"Extracted Chip ID: **{chip_id}**")
                    
                    if chip_id:
                        safe_chip_id = chip_id.replace("\n", " ").strip()
                        
                        # 3. Download Datasheet
                        st.write(f"🌐 Fetching Datasheet for '{safe_chip_id}'...")
                        pdf_path = download_datasheet(safe_chip_id)
                        
                        if pdf_path and os.path.exists(pdf_path):
                            st.success(f"Datasheet downloaded successfully!")
                            st.session_state["pdf_path"] = pdf_path
                            st.rerun() # Refresh to show chat
                        else:
                            st.error("No datasheet found online.")
                            status.update(label="Datasheet not found", state="error")
                else:
                    st.error("Failed to crop the image.")

# 4. Chat Interface
if "pdf_path" in st.session_state:
    st.divider()
    st.subheader(f"💬 Chat with the Datasheet")
    
    rag_chain = initialize_rag(st.session_state["pdf_path"], openai_api_key)
    
    if rag_chain:
        if "messages" not in st.session_state:
            st.session_state.messages = []
            
        # Display chat history
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                
        # Chat Input
        if prompt := st.chat_input("Ask a question about the chip (e.g. 'What is the absolute maximum voltage?')"):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
                
            with st.chat_message("assistant"):
                with st.spinner("Reading datasheet..."):
                    response = rag_chain.invoke({"input": prompt})
                    answer = response["answer"]
                    st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})

elif uploaded_file and not openai_api_key:
    st.warning("Please enter your OpenAI API key in the sidebar to proceed.")
