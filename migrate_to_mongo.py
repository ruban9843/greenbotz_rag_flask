import os
import json
import shutil
import gridfs
from pymongo import MongoClient
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
USER_DATA_DIR = "user_data"
UPLOAD_FOLDER = "datas"

def migrate_to_mongodb():
    """Migrate all local JSON data to MongoDB"""
    if not MONGO_URI:
        print("❌ Error: MONGO_URI not set in .env file")
        return False
        
    try:
        client = MongoClient(MONGO_URI)
        db = client.ragchat
        fs = gridfs.GridFS(db)
        
        # Test connection
        db.command("ping")
        print("✅ Connected to MongoDB Atlas!")
        
        # 1. Migrate users
        print("\n🔄 Migrating users...")
        users_migrated = migrate_users(db)
        
        # 2. Migrate documents
        print("\n🔄 Migrating documents...")
        docs_migrated = migrate_documents(db)
        
        # 3. Migrate chats
        print("\n🔄 Migrating chats...")
        chats_migrated = migrate_chats(db)
        
        # 4. Migrate files
        print("\n🔄 Migrating files...")
        files_migrated = migrate_files(db, fs)
        
        print("\n✅ Migration complete!")
        print(f"  - Users: {users_migrated}")
        print(f"  - Documents: {docs_migrated}")
        print(f"  - Chats: {chats_migrated}")
        print(f"  - Files: {files_migrated}")
        
        return True
    except Exception as e:
        print(f"❌ Error connecting to MongoDB: {e}")
        return False

def migrate_users(db):
    """Migrate users from JSON to MongoDB"""
    user_count = 0
    user_db_path = os.path.join(USER_DATA_DIR, 'users.json')
    
    if not os.path.exists(user_db_path):
        print("  - No users JSON file found")
        return user_count
    
    with open(user_db_path, 'r') as f:
        users = json.load(f)
    
    for username, user_data in users.items():
        # Check if user already exists
        if db.users.find_one({"username": username}):
            print(f"  - User {username} already exists, skipping")
            continue
            
        user_id = user_data.get("id")
        
        # Create user document
        user_doc = {
            "_id": user_id,
            "username": username,
            "password_hash": user_data.get("password_hash"),
            "created_at": datetime.now()
        }
        
        db.users.insert_one(user_doc)
        user_count += 1
        print(f"  - Migrated user: {username}")
    
    return user_count

def migrate_documents(db):
    """Migrate documents from JSON to MongoDB"""
    doc_count = 0
    
    # Loop through user directories
    for user_dir in os.listdir(USER_DATA_DIR):
        user_path = os.path.join(USER_DATA_DIR, user_dir)
        if not os.path.isdir(user_path):
            continue
            
        user_id = user_dir
        docs_path = os.path.join(user_path, "documents.json")
        
        if not os.path.exists(docs_path):
            continue
            
        with open(docs_path, 'r') as f:
            try:
                docs = json.load(f)
            except json.JSONDecodeError:
                print(f"  - Error parsing documents for user {user_id}")
                continue
        
        for doc in docs:
            # Ensure document has proper ID
            if "id" in doc and "_id" not in doc:
                doc["_id"] = doc["id"]
            
            # Add user_id to document
            doc["user_id"] = user_id
            
            # Check if document already exists
            existing = db.documents.find_one({"_id": doc["_id"]})
            if existing:
                db.documents.update_one({"_id": doc["_id"]}, {"$set": doc})
                print(f"  - Updated document: {doc.get('name')}")
            else:
                db.documents.insert_one(doc)
                doc_count += 1
                print(f"  - Migrated document: {doc.get('name')}")
    
    return doc_count

def migrate_chats(db):
    """Migrate chats from JSON to MongoDB"""
    chat_count = 0
    
    # Loop through user directories
    for user_dir in os.listdir(USER_DATA_DIR):
        user_path = os.path.join(USER_DATA_DIR, user_dir)
        if not os.path.isdir(user_path):
            continue
            
        user_id = user_dir
        chats_path = os.path.join(user_path, "chats.json")
        
        if not os.path.exists(chats_path):
            continue
            
        with open(chats_path, 'r') as f:
            try:
                chats = json.load(f)
            except json.JSONDecodeError:
                print(f"  - Error parsing chats for user {user_id}")
                continue
        
        for chat_id, chat_data in chats.items():
            # Add user_id to chat
            chat_data["user_id"] = user_id
            
            # Check if chat already exists
            existing = db.chats.find_one({"_id": chat_id})
            if existing:
                db.chats.update_one({"_id": chat_id}, {"$set": chat_data})
                print(f"  - Updated chat: {chat_data.get('name')}")
            else:
                # Insert with correct _id
                db.chats.insert_one({"_id": chat_id, **chat_data})
                chat_count += 1
                print(f"  - Migrated chat: {chat_data.get('name')}")
    
    return chat_count

def migrate_files(db, fs):
    """Migrate files from local storage to GridFS"""
    file_count = 0
    
    # Only migrate if upload folder exists
    if not os.path.exists(UPLOAD_FOLDER):
        return file_count
    
    # Loop through user directories in uploads folder
    for user_dir in os.listdir(UPLOAD_FOLDER):
        user_path = os.path.join(UPLOAD_FOLDER, user_dir)
        if not os.path.isdir(user_path):
            continue
            
        user_id = user_dir
        
        # Loop through files
        for filename in os.listdir(user_path):
            file_path = os.path.join(user_path, filename)
            if not os.path.isfile(file_path):
                continue
                
            # Skip temp files and hidden files
            if filename.startswith('.'):
                continue
                
            # Determine content type based on extension
            ext = os.path.splitext(filename)[1].lower()
            content_type = get_content_type(ext)
            
            # Check if file already exists in GridFS (by filename and user_id)
            existing = list(fs.find({"filename": filename, "user_id": user_id}))
            if existing:
                print(f"  - File {filename} already exists for user {user_id}, skipping")
                continue
            
            # Read file and store in GridFS
            with open(file_path, 'rb') as f:
                file_data = f.read()
                file_id = fs.put(
                    file_data,
                    filename=filename,
                    content_type=content_type,
                    user_id=user_id
                )
                file_count += 1
                print(f"  - Migrated file: {filename}")
    
    return file_count

def get_content_type(ext):
    """Get MIME type based on file extension"""
    content_types = {
        '.txt': 'text/plain',
        '.pdf': 'application/pdf',
        '.doc': 'application/msword',
        '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
        '.csv': 'text/csv',
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png'
    }
    return content_types.get(ext, 'application/octet-stream')

if __name__ == "__main__":
    migrate_to_mongodb()
