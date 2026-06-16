import os
from fastapi import FastAPI
from fastapi.responses import JSONResponse,FileResponse
from fastapi.middleware.cors import CORSMiddleware
from model import preprocessor
from pydantic import BaseModel


app = FastAPI(title = "News Summarization and Detection")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_index():
    return FileResponse(os.path.join(os.path.dirname(__file__), "templates/index.html"))



class Query(BaseModel):
    query: str
    max_results: int = 10
    include_sources: bool = True

@app.post('/ask')
def ask(data: Query):
    articles = preprocessor.build_articles(data.query, max_results=data.max_results)
    docs = preprocessor.build_documents(articles)
    vc = preprocessor.build_vectorstore(docs)
    retriever = vc.as_retriever(search_type='similarity', search_kwargs={'k': 4})
    result = preprocessor.summarize(
        query=data.query,
        retriever=retriever,
        include_sources=data.include_sources,
        docs=docs,
    )
    return JSONResponse(status_code=200, content=result)