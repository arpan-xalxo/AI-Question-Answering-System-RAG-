# main.py
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from api.routes import router
from api.logging_config import setup_logging, logger

# 1. Initialize Logging
setup_logging()

app = FastAPI(
    title="AI Document QA — RAG API",
    description="Upload PDFs and ask questions. Powered by FAISS + Sentence Transformers + OpenAI.",
    version="1.0.0",
)

# 2. Add Global Exception Handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global exception caught: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "A critical server error occurred. Please check server logs for details."},
    )

# 3. CORS & Middleware

# CORS — allows React frontend (or curl) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")


@app.get("/")
async def root():
    return {"message": "RAG API is running. Visit /docs for the Swagger UI."}