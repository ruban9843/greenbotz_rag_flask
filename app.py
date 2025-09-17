import os
import uuid
import shutil
import re
import json
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_from_directory, session, redirect, url_for
from werkzeug.security import generate_password_hash, check_password_hash
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import (
    TextLoader, PyPDFLoader, Docx2txtLoader, RecursiveUrlLoader
)
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, ServerSelectionTimeoutError
import gridfs

load_dotenv()

# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------

UPLOAD_FOLDER = "datas"
PERSIST_DIR = "chroma_db"
# USER_DATA_DIR = "user_data"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PERSIST_DIR, exist_ok=True)
# os.makedirs(USER_DATA_DIR, exist_ok=True)

# ------------------------------------------------------------------
# MongoDB Connection
# ------------------------------------------------------------------

try:
    mongo_client = MongoClient(os.getenv("MONGO_URI"), serverSelectionTimeoutMS=5000)
    # Verify connection
    mongo_client.admin.command('ping')
    db = mongo_client.ragchat
    fs = gridfs.GridFS(db)
    print("ok Connected to MongoDB Atlas!")
except (ConnectionFailure, ServerSelectionTimeoutError) as e:
    print(f"❌ Failed to connect to MongoDB Atlas: {e}")                                                                                                    
    # Fallback to local storage if MongoDB connection fails
    db = None
    fs = None

# ------------------------------------------------------------------
# LLM + EMBEDDINGS + VECTORSTORE
# ------------------------------------------------------------------
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(
    embedding_function=embeddings,
    collection_name="txt_rag",
    persist_directory=PERSIST_DIR
    # Note: persistence is handled automatically in newer versions
)

llm = ChatGroq(
    groq_api_key=os.getenv("API_KEY"),
    model="llama-3.1-8b-instant",
    temperature=0.7,
    max_tokens=1024,
)

prompt = PromptTemplate(
    template="""You are GreenBotz, an expert internal assistant for GreenBotz employees.
Answer the question using the context below when possible. If the context is empty or does not contain the answer, reply with a brief, polite response (max 1 sentence) instead of saying you lack information.
Context: {context}
Question: {question}
GreenBotz:""",
    input_variables=["context", "question"],
)

# ------------------------------------------------------------------
# USER MANAGEMENT (MongoDB only)
# ------------------------------------------------------------------
def get_user_by_username(username):
    return db.users.find_one({"username": username})

def get_user_by_id(user_id):
    return db.users.find_one({"_id": user_id})

def create_user(username, password):
    user_id = str(uuid.uuid4())
    user = {
        "_id": user_id,
        "username": username,
        "password_hash": generate_password_hash(password),
        "created_at": datetime.now()
    }
    db.users.insert_one(user)
    return user_id

# ------------------------------------------------------------------
# DOCUMENT MANAGEMENT (MongoDB only)
# ------------------------------------------------------------------
def load_user_documents(user_id):
    docs = list(db.documents.find({"user_id": user_id}))
    for doc in docs:
        if "_id" in doc and "id" not in doc:
            doc["id"] = str(doc["_id"])
    return docs

def save_user_document(user_id, document):
    document["user_id"] = user_id
    if "_id" not in document:
        document["_id"] = document.get("id", str(uuid.uuid4()))
    db.documents.update_one(
        {"_id": document["_id"]},
        {"$set": document},
        upsert=True
    )

def delete_user_document(user_id, doc_id):
    db.documents.delete_one({"_id": doc_id, "user_id": user_id})

def save_user_documents(user_id, documents):
    db.documents.delete_many({"user_id": user_id})
    if documents:
        for doc in documents:
            doc["user_id"] = user_id
            if "_id" not in doc:
                doc["_id"] = doc.get("id", str(uuid.uuid4()))
        db.documents.insert_many(documents)

# ------------------------------------------------------------------
# CHAT MANAGEMENT (MongoDB only)
# ------------------------------------------------------------------
def load_user_chats(user_id):
    chats = {}
    for chat in db.chats.find({"user_id": user_id}):
        chat_id = str(chat["_id"])
        chat_copy = chat.copy()
        if "_id" in chat_copy:
            del chat_copy["_id"]
        chats[chat_id] = chat_copy
    return chats

def get_user_chat(user_id, chat_id):
    return db.chats.find_one({"_id": chat_id, "user_id": user_id})

def save_user_chat(user_id, chat_id, chat_data):
    chat_data["user_id"] = user_id
    db.chats.update_one(
        {"_id": chat_id},
        {"$set": chat_data},
        upsert=True
    )

def delete_user_chat(user_id, chat_id):
    db.chats.delete_one({"_id": chat_id, "user_id": user_id})

def save_user_chats(user_id, chats):
    db.chats.delete_many({"user_id": user_id})
    for chat_id, chat_data in chats.items():
        chat_data["user_id"] = user_id
        chat_data_copy = chat_data.copy()
        db.chats.insert_one({"_id": chat_id, **chat_data_copy})

# ------------------------------------------------------------------
# FILE STORAGE (MongoDB/GridFS only)
# ------------------------------------------------------------------
def save_file_to_db(file_data, filename, content_type, user_id):
    file_id = fs.put(
        file_data, 
        filename=filename, 
        content_type=content_type,
        user_id=user_id
    )
    return file_id

def get_file_from_db(file_id):
    if fs is not None and fs.exists(file_id):
        grid_out = fs.get(file_id)
        return grid_out.read(), grid_out.content_type, grid_out.filename
    return None, None, None

# ------------------------------------------------------------------
# UTILITIES
# ------------------------------------------------------------------



def bs4_extractor(html: str) -> str:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["nav", "header", "footer", "script", "style", "aside"]):
        tag.decompose()
    return soup.get_text(" ", strip=True)

def load_single(path_or_url: str, user_id: str) -> tuple[list[Document], dict]:
    item = str(path_or_url)
    doc_info = {
        "id": str(uuid.uuid4()),
        "path": item,
        "name": os.path.basename(item),
        "type": "url" if item.startswith("http") else "file",
        "date_added": datetime.now().isoformat(),
        "selected": True,
        "user_id": user_id
    }
    if item.startswith("http"):
        loader = RecursiveUrlLoader(
            url=item,
            max_depth=2,
            extractor=bs4_extractor,
            link_regex=re.compile(r"https?://[\w\.-]+/([^?]+\.(html|php|)$|$)", re.I),
            use_async=True,
            timeout=10,
            check_response_status=True,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
        )
        docs = loader.load()
        print(f"[URL] loaded {len(docs)} pages from {item}")
        filtered = [d for d in docs if len(d.page_content) > 50]
        print(f"[URL] {len(filtered)} pages after filter")
        doc_info["name"] = item
        return filtered, doc_info

    # File handling (Chroma still uses local files)
    ext = os.path.splitext(item)[1].lower()
    user_upload_dir = os.path.join(UPLOAD_FOLDER, user_id)
    os.makedirs(user_upload_dir, exist_ok=True)
    dest = os.path.join(user_upload_dir, os.path.basename(item))
    if not os.path.exists(dest):
        shutil.copy(item, dest)
    if ext == ".txt":
        return TextLoader(dest, encoding="utf-8").load(), doc_info
    if ext == ".pdf":
        return PyPDFLoader(dest).load(), doc_info
    if ext == ".docx":
        return Docx2txtLoader(dest).load(), doc_info
    raise ValueError(f"Unsupported file type: {ext}")

def get_user_retriever(user_id, doc_ids=None):
    user_docs = load_user_documents(user_id)
    if doc_ids is None:
        doc_ids = [doc["id"] for doc in user_docs if doc.get("selected", True)]
    if not doc_ids:
        return vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 0}
        )
    metadata_filter = {"filter": {"doc_id": {"$in": doc_ids}}} if doc_ids else {}
    return vectorstore.as_retriever(
        search_type="mmr", 
        search_kwargs={"k": 6, "fetch_k": 20, **metadata_filter}
    )

def ingest(paths_or_urls, user_id) -> tuple[int, list]:
    docs = []
    doc_infos = []
    for item in paths_or_urls:
        try:
            loaded_docs, doc_info = load_single(item, user_id)
            for doc in loaded_docs:
                if not hasattr(doc, 'metadata'):
                    doc.metadata = {}
                doc.metadata["doc_id"] = doc_info["id"]
            docs.extend(loaded_docs)
            doc_infos.append(doc_info)
        except Exception as e:
            print(f"[ingest error] {e}")
    if not docs:
        return 0, []
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)
    splits = splitter.split_documents(docs)
    vectorstore.add_documents(splits)
    for doc_info in doc_infos:
        save_user_document(user_id, doc_info)
    return len(splits), doc_infos

# ------------------------------------------------------------------
# FLASK ROUTES
# ------------------------------------------------------------------
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.secret_key = os.getenv("FLASK_SECRET_KEY", "default-secret-key")

@app.route("/")
def index():
    if "user_id" not in session:
        return redirect("/login")
    return render_template("index.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        
        user = get_user_by_username(username)
        
        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user.get("_id") or user.get("id")
            session["username"] = username
            return redirect("/")
        return render_template("login.html", error="Invalid username or password")
    
    return render_template("login.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        
        if not username or not password:
            return render_template("register.html", error="Username and password are required")
        
        existing_user = get_user_by_username(username)
        if existing_user:
            return render_template("register.html", error="Username already exists")
        
        user_id = create_user(username, password)
        
        session["user_id"] = user_id
        session["username"] = username
        return redirect("/")
    
    return render_template("register.html")

@app.route("/logout")
def logout():
    session.pop("user_id", None)
    session.pop("username", None)
    return redirect("/login")

@app.route("/api/documents", methods=["GET"])
def list_documents():
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    user_docs = load_user_documents(session["user_id"])
    
    # Convert MongoDB ObjectId to string if needed
    for doc in user_docs:
        if "_id" in doc and not isinstance(doc["_id"], str):
            doc["_id"] = str(doc["_id"])
            doc["id"] = doc["_id"]
    
    return jsonify(user_docs)

@app.route("/api/documents/<doc_id>", methods=["PUT"])
def update_document(doc_id):
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    user_id = session["user_id"]
    user_docs = load_user_documents(user_id)
    
    for doc in user_docs:
        doc_id_field = doc.get("_id", doc.get("id"))
        if doc_id_field == doc_id:
            doc["selected"] = request.json.get("selected", doc.get("selected", True))
            save_user_document(user_id, doc)
            return jsonify({"success": True})
    
    return jsonify({"error": "Document not found"}), 404

@app.route("/api/documents/<doc_id>", methods=["DELETE"])
def delete_document(doc_id):
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    user_id = session["user_id"]
    
    # Delete document
    delete_user_document(user_id, doc_id)
    
    # Update chats that reference this document
    user_chats = load_user_chats(user_id)
    for chat_id, chat in user_chats.items():
        if "selected_docs" in chat and doc_id in chat["selected_docs"]:
            chat["selected_docs"].remove(doc_id)
            save_user_chat(user_id, chat_id, chat)
    
    return jsonify({"success": True})

@app.route("/api/chats", methods=["GET"])
def list_chats():
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    user_chats = load_user_chats(session["user_id"])
    return jsonify([{"id": cid, "name": data["name"]} for cid, data in user_chats.items()])

@app.route("/api/chats", methods=["POST"])
def create_chat():
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    user_id = session["user_id"]
    user_chats = load_user_chats(user_id)
    
    cid = str(uuid.uuid4())
    name = f"Chat {len(user_chats)+1}"
    
    chat_data = {
        "name": name, 
        "messages": [],
        "created_at": datetime.now().isoformat(),
        "selected_docs": []
    }
    
    save_user_chat(user_id, cid, chat_data)
    return jsonify({"id": cid, "name": name})

@app.route("/api/chats/<cid>", methods=["GET"])
def get_chat(cid):
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    chat = get_user_chat(session["user_id"], cid)
    if not chat:
        return jsonify({"name": "Unknown", "messages": []})
    
    # Remove MongoDB specific fields
    if "_id" in chat:
        del chat["_id"]
    if "user_id" in chat:
        del chat["user_id"]
    
    return jsonify(chat)

@app.route("/api/chats/<cid>/documents", methods=["POST"])
def update_chat_documents(cid):
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    user_id = session["user_id"]
    doc_ids = request.json.get("doc_ids", [])
    
    chat = get_user_chat(user_id, cid)
    if chat:
        chat["selected_docs"] = doc_ids
        save_user_chat(user_id, cid, chat)
        return jsonify({"success": True})
    
    return jsonify({"error": "Chat not found"}), 404

@app.route("/api/chats/<cid>", methods=["DELETE"])
def delete_chat(cid):
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    delete_user_chat(session["user_id"], cid)
    return jsonify({"success": True})

@app.route("/api/chats/<cid>/rename", methods=["POST"])
def rename_chat(cid):
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    user_id = session["user_id"]
    name = request.json.get("name")
    
    chat = get_user_chat(user_id, cid)
    if chat and name:
        chat["name"] = name
        save_user_chat(user_id, cid, chat)
        return jsonify({"success": True})
    
    return jsonify({"success": False}), 400

@app.route("/api/user-info", methods=["GET"])
def get_user_info():
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    return jsonify({
        "user_id": session["user_id"],
        "username": session.get("username", "User")
    })

@app.route("/api/chats/<cid>/message", methods=["POST"])
def send_message(cid):
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    user_id = session["user_id"]
    chat = get_user_chat(user_id, cid)
    
    if not chat:
        return jsonify({"error": "Chat not found"}), 404
    
    msg = request.json.get("message")
    if not msg:
        return jsonify({"error": "Empty message"}), 400
    
    # Add the user message to chat history
    if "messages" not in chat:
        chat["messages"] = []
        
    chat["messages"].append({
        "role": "user", 
        "content": msg, 
        "timestamp": datetime.now().isoformat()
    })
    
    try:
        # Use selected documents for this chat if available, otherwise use all selected documents
        selected_docs = chat.get("selected_docs", [])
        
        # Get documents that are actually available (not deleted)
        user_docs = load_user_documents(user_id)
        available_doc_ids = [doc.get("_id", doc.get("id")) for doc in user_docs]
        
        # Filter selected docs to only include available docs
        if selected_docs:
            selected_docs = [doc_id for doc_id in selected_docs if doc_id in available_doc_ids]
            # If specific documents were selected but none are available now, use no documents
            retriever = get_user_retriever(user_id, selected_docs)
        else:
            # Use all currently selected documents
            retriever = get_user_retriever(user_id)
        
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt},
        )
        
        res = qa_chain.invoke({"query": msg})
        reply = res["result"]
        
        # Extract sources for citation, but only include existing documents
        sources = []
        if "source_documents" in res:
            for doc in res["source_documents"]:
                if "doc_id" in doc.metadata and doc.metadata["doc_id"] in available_doc_ids:
                    sources.append(doc.metadata["doc_id"])
        
        chat["messages"].append({
            "role": "bot", 
            "content": reply, 
            "timestamp": datetime.now().isoformat(),
            "sources": list(set(sources))  # Deduplicate sources
        })
        
    except Exception as e:
        reply = f"Sorry, something went wrong: {str(e)}"
        chat["messages"].append({
            "role": "bot", 
            "content": reply,
            "timestamp": datetime.now().isoformat(),
            "error": True
        })
    
    save_user_chat(user_id, cid, chat)
    return jsonify({"reply": reply})

@app.route("/api/upload", methods=["POST"])
def upload():
    if "user_id" not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    user_id = session["user_id"]
    files = request.files.getlist("files")
    urls = [u.strip() for u in request.form.get("urls", "").splitlines() if u.strip()]
    
    saved = []
    for f in files:
        if f.filename == "":
            continue
        
        # Save file data to GridFS
        file_id = save_file_to_db(f.read(), f.filename, f.content_type, user_id)
        # Save file to a temp path for ingestion (Chroma needs local file)
        user_upload_dir = os.path.join(app.config["UPLOAD_FOLDER"], user_id)
        os.makedirs(user_upload_dir, exist_ok=True)
        temp_path = os.path.join(user_upload_dir, f.filename)
        f.stream.seek(0)
        with open(temp_path, "wb") as out_f:
            out_f.write(f.read())
        saved.append(temp_path)
    
    items = saved + urls
    if items:
        n, docs = ingest(items, user_id)
        # Ensure returned docs show the filename
        for doc in docs:
            if doc.get("type") == "file":
                doc["name"] = os.path.basename(doc.get("path", doc.get("name", "")))
        return jsonify({
            "success": True, 
            "chunks": n,
            "documents": docs
        })
    
    return jsonify({"success": False, "message": "Nothing to process"})

# ------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)





