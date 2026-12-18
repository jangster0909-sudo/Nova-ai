
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from groq import Groq, APIError

app = FastAPI(title="NEXUS AI")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class ChatRequest(BaseModel):
    message: str


@app.get("/")
async def home():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return {"message": "NEXUS AI server is running."}


@app.get("/health")
async def health():
    return {"status": "ok", "provider": "Groq"}


@app.post("/api/chat")
@app.post("/chat")
async def chat(req: ChatRequest):
    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY가 Render Environment에 설정되지 않았습니다."
        )

    if not req.message.strip():
        raise HTTPException(
            status_code=400,
            detail="메시지를 입력해 주세요."
        )

    try:
        client = Groq(api_key=api_key)

        result = client.chat.completions.create(
            model=os.getenv(
                "GROQ_MODEL",
                "llama-3.3-70b-versatile"
            ),
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are NEXUS AI, a helpful and capable "
                        "general-purpose AI assistant. "
                        "Answer accurately, clearly, and in the "
                        "same language as the user."
                    )
                },
                {
                    "role": "user",
                    "content": req.message
                }
            ],
            temperature=0.7,
            max_tokens=4096
        )

        answer = result.choices[0].message.content

        return {"reply": answer or "답변을 생성하지 못했습니다."}

    except APIError as e:
        print("Groq API error:", str(e))
        raise HTTPException(
            status_code=502,
            detail="Groq API 요청에 실패했습니다. API 키, 모델 및 사용 한도를 확인해 주세요."
        )

    except Exception as e:
        print("Server error:", str(e))
        raise HTTPException(
            status_code=500,
            detail="서버 내부 오류가 발생했습니다."
        )
