import os
import cv2
import requests
import easyocr
import time
from inference_sdk import InferenceHTTPClient
from duckduckgo_search import DDGS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# ==========================================
# 1. Object Detection (Roboflow)
# ==========================================
def detect_chip(image_path, api_key="ecYa4IFHUjrETwhVFvJJ", workspace="nvav", workflow="detect-count-and-visualize"):
    """
    Run the Roboflow workflow to detect the chip.
    Returns the bounding box coordinates [x0, y0, x1, y1] for the largest detection.
    """
    client = InferenceHTTPClient(
        api_url="https://serverless.roboflow.com",
        api_key=api_key
    )
    
    print(f"[*] Running Roboflow object detection on {image_path}...")
    result = client.run_workflow(
        workspace_name=workspace,
        workflow_id=workflow,
        images={"image": image_path},
        use_cache=True
    )
    
    print("[*] Raw result:", result)
    
    # Try to extract the bounding box from the Inference API output
    # By default, Roboflow workflows with object detection return predictions
    return extract_bbox_from_roboflow(result)

def extract_bbox_from_roboflow(result):
    """
    Helper to extract the bounding box from standard roboflow dict format.
    """
    try:
        # Standard dict outputs often have an array of predictions
        # Check if the result is a dictionary and has 'predictions'
        # Or if it's nested under a certain name (depends on workflow config)
        
        # Scenario 1: standard list of dicts directly containing predictions under a block name
        node_output = result[0] if isinstance(result, list) else result
        for key, val in node_output.items():
            if isinstance(val, list) and len(val) > 0 and isinstance(val[0], dict) and 'x' in val[0] and 'y' in val[0]:
                pred = val[0]  # Take the first detected object
                x_center = pred['x']
                y_center = pred['y']
                width = pred['width']
                height = pred['height']
                
                x0 = int(x_center - width / 2)
                y0 = int(y_center - height / 2)
                x1 = int(x_center + width / 2)
                y1 = int(y_center + height / 2)
                return [x0, y0, x1, y1]
    except Exception as e:
        print(f"[-] Error extracting bbox: {e}")
    return None

def crop_image(image_path, bbox):
    """
    Crops the image using the provided bounding box and returns the cropped image array.
    """
    if not bbox:
         return None
    image = cv2.imread(image_path)
    if image is None:
        print(f"[-] Could not read image at {image_path}")
        return None
    
    x0, y0, x1, y1 = bbox
    # Ensure coordinates are within image boundaries
    h, w = image.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)

    crop = image[y0:y1, x0:x1]
    return crop

# ==========================================
# 2. OCR (EasyOCR)
# ==========================================
def perform_ocr(image_array):
    """
    Runs EasyOCR on the cropped image array to extract the Chip ID.
    """
    print("[*] Initializing EasyOCR (this may take a moment to load the model)...")
    reader = easyocr.Reader(['en'], gpu=False) # Set gpu=True if CUDA is available
    print("[*] Performing OCR...")
    results = reader.readtext(image_array, detail=0)
    
    if not results:
         return None
    
    # Simple heuristic: join all found text chunks
    chip_id = " ".join(results).strip()
    return chip_id

# ==========================================
# 3. Datasheet Retrieval
# ==========================================
def download_datasheet(chip_id, output_dir="datasheets"):
    """
    Uses DuckDuckGo to search for the PDF datasheet of the chip, then downloads it.
    """
    os.makedirs(output_dir, exist_ok=True)
    query = f"{chip_id} datasheet filetype:pdf"
    
    print(f"[*] Searching web for: '{query}'")
    ddgs = DDGS()
    try:
        results = list(ddgs.text(query, max_results=3))
    except Exception as e:
        print(f"[-] DuckDuckGo search failed: {e}")
        return None

    for res in results:
        url = res.get('href', '')
        if url.endswith('.pdf'):
            print(f"[*] Found PDF: {url}")
            try:
                print(f"[*] Downloading PDF...")
                headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
                response = requests.get(url, headers=headers, timeout=15)
                if response.status_code == 200:
                    filename = os.path.join(output_dir, f"{chip_id.replace(' ', '_').replace('/', '_')}.pdf")
                    with open(filename, 'wb') as f:
                        f.write(response.content)
                    print(f"[+] Datasheet saved to {filename}")
                    return filename
            except Exception as e:
                print(f"[-] Error downloading {url}: {e}")
    
    print("[-] No valid PDF found or downloaded.")
    return None

# ==========================================
# 4. RAG Chatbot
# ==========================================
def run_rag_chatbot(pdf_path, openai_api_key=None):
    """
    Initializes a RAG pipeline over the given PDF and starts an interactive chat loop.
    You will need a valid API key (e.g., OPENAI_API_KEY environment variable).
    """
    if not openai_api_key:
        openai_api_key = os.environ.get("OPENAI_API_KEY")
    
    if not openai_api_key:
        print("[-] Please set your OPENAI_API_KEY environment variable to use the Chatbot.")
        print("    Example: set OPENAI_API_KEY=sk-...")
        return

    print(f"[*] Loading and parsing PDF: {pdf_path}")
    try:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
    except Exception as e:
        print(f"[-] Error loading PDF: {e}")
        return

    print("[*] Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    print("[*] Creating vector database...")
    # Using OpenAI Embeddings
    vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings(api_key=openai_api_key))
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
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    print("\n==================================================")
    print("🤖 Chatbot initialized! Ask questions about the chip.")
    print("Type 'quit' or 'exit' to stop.")
    print("==================================================")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ['quit', 'exit']:
            break
        
        response = rag_chain.invoke({"input": user_input})
        print(f"Bot: {response['answer']}\n")

# ==========================================
# Main Execution Flow
# ==========================================
if __name__ == "__main__":
    
    # --- STEP 0: Configure ---
    # Put the path to your image here:
    target_image_path = "YOUR_IMAGE.jpg" 
    
    if not os.path.exists(target_image_path):
        print(f"[-] Could not find image at '{target_image_path}'. Please set the correct path in the script.")
    else:
        # --- STEP 1: Detect Chip ---
        bbox = detect_chip(target_image_path)
        
        if not bbox:
            print("[-] Detection failed or could not parse bounding box. Skipping to manual ID.")
            chip_id = input("Enter Chip ID manually: ")
        else:
            print(f"[+] Detected Chip at: {bbox}")
            
            # --- STEP 2: Crop and OCR ---
            cropped_img = crop_image(target_image_path, bbox)
            
            if cropped_img is not None:
                cv2.imwrite("cropped_chip.jpg", cropped_img)
                print("[+] Saved cropped area as 'cropped_chip.jpg' for verification.")
                
                chip_id = perform_ocr(cropped_img)
                print(f"[+] OCR Extracted Chip ID: {chip_id}")
            else:
                chip_id = input("[-] Could not crop image. Enter Chip ID manually: ")
        
        # Ensure we have a chip ID
        if chip_id:
            safe_chip_id = chip_id.replace("\n", " ").strip()
            print(f"[*] Proceeding with Chip ID: '{safe_chip_id}'")
            
            # --- STEP 3: Datasheet Retrieval ---
            pdf_file = download_datasheet(safe_chip_id)
            
            # --- STEP 4: RAG Chatbot ---
            if pdf_file and os.path.exists(pdf_file):
                run_rag_chatbot(pdf_file)
            else:
                print("[-] No PDF downloaded automatically.")
                manual_pdf = input("If you downloaded it manually, enter the path here (or hit enter to skip): ")
                if os.path.exists(manual_pdf):
                     run_rag_chatbot(manual_pdf)
