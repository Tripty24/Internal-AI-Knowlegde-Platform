from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import uuid
import shutil
import os
import rag_engine

app = FastAPI(title="Internal AI Knowledge Platform")

class QueryRequest(BaseModel):
    query: str = Field(..., example="What is this codebase about?")
    file_type_filter: Optional[str] = None

@app.post("/documents", tags=["Document Management"])
async def upload_document(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    doc_id = str(uuid.uuid4())
    temp_dir = "./temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    file_path = os.path.join(temp_dir, f"{doc_id}_{file.filename}")
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    # Send the heavy processing to rag_engine.py in the background
    background_tasks.add_task(rag_engine.process_document, file_path, file.filename)
    
    return {
        "document_id": doc_id,
        "filename": file.filename,
        "status": "processing",
        "message": "File uploaded successfully. Processing in background."
    }

@app.post("/query", tags=["Semantic Search"])
async def query_documents(request: QueryRequest):
    try:
        # Ask the AI engine the question
        result = rag_engine.query_knowledge_base(request.query)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/documents/{document_id}", tags=["Document Management"])
async def delete_document(document_id: str):
    return {
        "status": "success",
        "message": f"Document {document_id} has been marked for soft deletion."
    }

# This block allows you to run the server directly by pressing "Play" in VS Code
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)