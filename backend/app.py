from fastapi import FastAPI, File, UploadFile
from OCR.processor import extract_fields
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/extract")
async def extract_data(front: UploadFile = File(...), back: UploadFile = File(...)):
    fields = await extract_fields(front, back)
    return fields
