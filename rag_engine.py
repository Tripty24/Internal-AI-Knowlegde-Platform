import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# WARNING: Paste your Google AI Studio API key here
os.environ["GOOGLE_API_KEY"] = "YOUR_API_KEY_HERE"

CHROMA_PATH = "./chroma_db"

def process_document(file_path: str, file_name: str):
    print(f"Background Task: Starting to process {file_name}...")
    
    if file_name.endswith('.pdf'):
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(documents)
    elif file_name.endswith('.py'):
        loader = TextLoader(file_path)
        documents = loader.load()
        splitter = RecursiveCharacterTextSplitter.from_language(
            language=Language.PYTHON, chunk_size=800, chunk_overlap=100
        )
        chunks = splitter.split_documents(documents)
    else:
        print("Unsupported file type.")
        return

    for chunk in chunks:
        chunk.metadata["file_name"] = file_name

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=CHROMA_PATH)
    print(f"Background Task: Successfully stored {len(chunks)} chunks for {file_name}!")

def query_knowledge_base(query_text: str):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_store = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    
    system_prompt = (
        "You are an internal engineering assistant. Use the following retrieved context "
        "to answer the question. If you don't know the answer, say that you don't know."
        "\n\nContext: {context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    response = rag_chain.invoke({"input": query_text})
    
    return {
        "answer": response["answer"],
        "sources": [doc.page_content for doc in response["context"]]
    }