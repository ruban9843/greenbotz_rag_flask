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
USER_DATA_DIR = "user_data"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PERSIST_DIR, exist_ok=True)
os.makedirs(USER_DATA_DIR, exist_ok=True)

# ------------------------------------------------------------------
# MongoDB Connection
# ------------------------------------------------------------------
try:
    mongo_client = MongoClient(os.getenv("MONGO_URI"), serverSelectionTimeoutMS=5000)
    # Verify connection
    mongo_client.admin.command('ping')
    db = mongo_client.ragchat
    fs = gridfs.GridFS(db)
    print("✅ Connected to MongoDB Atlas!")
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
# USER MANAGEMENT
# ------------------------------------------------------------------
def get_user_by_username(username):
    """Get a user by username from MongoDB"""
    if db is not None:
        return db.users.find_one({"username": username})
    else:
        # Fallback to local JSON
        users = load_users_from_json()
        return users.get(username)

def get_user_by_id(user_id):
    """Get a user by ID from MongoDB"""
    if db is not None:
        return db.users.find_one({"_id": user_id})
    else:
        # Fallback to local JSON
        users = load_users_from_json()
        for username, user in users.items():
            if user.get("id") == user_id:
                user["username"] = username
                return user
        return None

def create_user(username, password):
    """Create a new user in MongoDB"""
    user_id = str(uuid.uuid4())
    user = {
        "_id": user_id,
        "username": username,
        "password_hash": generate_password_hash(password),
        "created_at": datetime.now()
    }
    
    if db is not None:
        db.users.insert_one(user)
    else:
        # Fallback to local JSON
        users = load_users_from_json()
        users[username] = {
            "id": user_id,
            "password_hash": user["password_hash"]
        }
        save_users_to_json(users)
    
    return user_id

# Legacy JSON methods for fallback
def get_user_db_path():
    return os.path.join(USER_DATA_DIR, 'users.json')

def load_users_from_json():
    user_db_path = get_user_db_path()
    if os.path.exists(user_db_path):
        with open(user_db_path, 'r') as f:
            return json.load(f)
    return {}

def save_users_to_json(users):
    with open(get_user_db_path(), 'w') as f:
        json.dump(users, f)

# ------------------------------------------------------------------
# DOCUMENT MANAGEMENT
# ------------------------------------------------------------------
def load_user_documents(user_id):
    """Get documents for a user from MongoDB"""
    if db is not None:
        docs = list(db.documents.find({"user_id": user_id}))
        # Convert _id to id for consistency
        for doc in docs:
            if "_id" in doc and "id" not in doc:
                doc["id"] = str(doc["_id"])
        return docs
    else:
        # Fallback to local JSON
        user_data_path = get_user_data_path(user_id)
        user_docs_path = os.path.join(user_data_path, 'documents.json')
        if os.path.exists(user_docs_path):
            with open(user_docs_path, 'r') as f:
                return json.load(f)
        return []

def get_user_data_path(user_id):
    """Get the path to a user's data directory"""
    user_path = os.path.join(USER_DATA_DIR, user_id)
    os.makedirs(user_path, exist_ok=True)
    return user_path

def save_user_document(user_id, document):
    """Save a document for a user to MongoDB"""
    document["user_id"] = user_id
    
    if db is not None:
        if "_id" not in document:
            document["_id"] = document.get("id", str(uuid.uuid4()))
        db.documents.update_one(
            {"_id": document["_id"]},
            {"$set": document},
            upsert=True
        )
    else:
        # Fallback to local JSON
        docs = load_user_documents(user_id)
        for i, doc in enumerate(docs):
            if doc["id"] == document["id"]:
                docs[i] = document
                break
        else:
            docs.append(document)
        
        user_docs_path = os.path.join(get_user_data_path(user_id), 'documents.json')
        with open(user_docs_path, 'w') as f:
            json.dump(docs, f)

def delete_user_document(user_id, doc_id):
    """Delete a document for a user from MongoDB"""
    if db is not None:
        db.documents.delete_one({"_id": doc_id, "user_id": user_id})
    else:
        # Fallback to local JSON
        docs = load_user_documents(user_id)
        docs = [doc for doc in docs if doc["id"] != doc_id]
        
        user_docs_path = os.path.join(get_user_data_path(user_id), 'documents.json')
        with open(user_docs_path, 'w') as f:
            json.dump(docs, f)

def save_user_documents(user_id, documents):
    """Save all documents for a user to MongoDB"""
    if db is not None:
        # Clear existing documents and insert new ones
        db.documents.delete_many({"user_id": user_id})
        if documents:
            for doc in documents:
                doc["user_id"] = user_id
                if "_id" not in doc:
                    doc["_id"] = doc.get("id", str(uuid.uuid4()))
            db.documents.insert_many(documents)
    else:
        # Fallback to local JSON
        user_docs_path = os.path.join(get_user_data_path(user_id), 'documents.json')
        with open(user_docs_path, 'w') as f:
            json.dump(documents, f)

# ------------------------------------------------------------------
# CHAT MANAGEMENT
# ------------------------------------------------------------------
def load_user_chats(user_id):
    """Get all chats for a user from MongoDB"""
    if db is not None:
        chats = {}
        for chat in db.chats.find({"user_id": user_id}):
            chat_id = str(chat["_id"])
            chat_copy = chat.copy()
            if "_id" in chat_copy:
                del chat_copy["_id"]
            chats[chat_id] = chat_copy
        return chats
    else:
        # Fallback to local JSON
        chats_path = os.path.join(get_user_data_path(user_id), 'chats.json')
        if os.path.exists(chats_path):
            with open(chats_path, 'r') as f:
                return json.load(f)
        return {}

def get_user_chat(user_id, chat_id):
    """Get a specific chat for a user from MongoDB"""
    if db is not None:
        chat = db.chats.find_one({"_id": chat_id, "user_id": user_id})
        return chat
    else:
        # Fallback to local JSON
        chats = load_user_chats(user_id)
        return chats.get(chat_id)

def save_user_chat(user_id, chat_id, chat_data):
    """Save a chat for a user to MongoDB"""
    chat_data["user_id"] = user_id
    
    if db is not None:
        # Ensure the _id field is set correctly
        db.chats.update_one(
            {"_id": chat_id},
            {"$set": chat_data},
            upsert=True
        )
    else:
        # Fallback to local JSON
        chats = load_user_chats(user_id)
        chats[chat_id] = chat_data
        
        chats_path = os.path.join(get_user_data_path(user_id), 'chats.json')
        with open(chats_path, 'w') as f:
            json.dump(chats, f)

def delete_user_chat(user_id, chat_id):
    """Delete a chat for a user from MongoDB"""
    if db is not None:
        db.chats.delete_one({"_id": chat_id, "user_id": user_id})
    else:
        # Fallback to local JSON
        chats = load_user_chats(user_id)
        if chat_id in chats:
            del chats[chat_id]
        
        chats_path = os.path.join(get_user_data_path(user_id), 'chats.json')
        with open(chats_path, 'w') as f:
            json.dump(chats, f)

def save_user_chats(user_id, chats):
    """Save all chats for a user to MongoDB"""
    if db is not None:
        # Delete existing chats for this user
        db.chats.delete_many({"user_id": user_id})
        
        # Insert all chats with proper structure
        for chat_id, chat_data in chats.items():
            chat_data["user_id"] = user_id
            chat_data_copy = chat_data.copy()
            db.chats.insert_one({"_id": chat_id, **chat_data_copy})
    else:
        # Fallback to local JSON
        chats_path = os.path.join(get_user_data_path(user_id), 'chats.json')
        with open(chats_path, 'w') as f:
            json.dump(chats, f)

# ------------------------------------------------------------------
# FILE STORAGE
# ------------------------------------------------------------------
def save_file_to_db(file_data, filename, content_type, user_id):
    """Save a file to GridFS"""
    if fs is not None:
        file_id = fs.put(
            file_data, 
            filename=filename, 
            content_type=content_type,
            user_id=user_id
        )
        return file_id
    else:
        # Fallback to local storage
        user_upload_dir = os.path.join(UPLOAD_FOLDER, user_id)
        os.makedirs(user_upload_dir, exist_ok=True)
        file_path = os.path.join(user_upload_dir, filename)
        
        with open(file_path, 'wb') as f:
            f.write(file_data)
        
        return file_path

def get_file_from_db(file_id):
    """Get a file from GridFS"""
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
        # keep pages longer than 50 chars
        filtered = [d for d in docs if len(d.page_content) > 50]
        print(f"[URL] {len(filtered)} pages after filter")
        
        doc_info["name"] = item
        return filtered, doc_info
    
    # File handling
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
        # Use all selected documents by default
        doc_ids = [doc["id"] for doc in user_docs if doc.get("selected", True)]
    
    if not doc_ids:
        # If no documents are selected, return a retriever that won't find anything
        return vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 0}  # Return no results
        )
    
    # Create a filter for the selected document IDs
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
            
            # Add unique doc_id to metadata for filtering later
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
    
    # Split and store documents
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)
    splits = splitter.split_documents(docs)
    vectorstore.add_documents(splits)
    
    # Update user's document list in MongoDB
    user_documents = load_user_documents(user_id)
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
        
        # Save file data to GridFS or local filesystem
        if fs is not None:
            file_id = save_file_to_db(f.read(), f.filename, f.content_type, user_id)
            # Save file to a temp path for ingestion
            user_upload_dir = os.path.join(app.config["UPLOAD_FOLDER"], user_id)
            os.makedirs(user_upload_dir, exist_ok=True)
            temp_path = os.path.join(user_upload_dir, f.filename)
            f.stream.seek(0)
            with open(temp_path, "wb") as out_f:
                out_f.write(f.read())
            saved.append(temp_path)
        else:
            user_upload_dir = os.path.join(app.config["UPLOAD_FOLDER"], user_id)
            os.makedirs(user_upload_dir, exist_ok=True)
            path = os.path.join(user_upload_dir, f.filename)
            f.save(path)
            saved.append(path)
    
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