"""公開版床邊故事產生器(Modal)。

部署：python -m modal deploy modal_app.py

需要事先準備(只做一次)：
  1. Secret「anthropic」，內含 ANTHROPIC_API_KEY
  2. Volume「story-voice」：
       /voice/voice.pth, voice.index, ref.wav, ref.txt     聲音模型與參考音
       /rvc_models/TTS/hubert/content-vec-best.safetensors  RVC 需要的特徵模型
       /rvc_models/TTS/RVC/rmvpe.pt                         RVC 需要的音高模型

費用控制：
  - 全站每天最多 DAILY_LIMIT 篇、每個 IP 每天最多 PER_IP_LIMIT 篇
  - GPU 同時只開 1 台，閒置 SCALEDOWN 秒就關機
  - 只能輸入主題，故事一定由 Claude 寫(不提供念任意文字的功能)
"""
import base64
from pathlib import Path

import modal

DAILY_LIMIT = 20
PER_IP_LIMIT = 3
MAX_TOPIC_CHARS = 30
SCALEDOWN = 120
ALLOWED_ORIGINS = ["https://liuhaoyu10.github.io"]

BREEZY_COMMIT = "d592c9d3e8927a0f53f68616387060dcd32a05ea"
SUITE_COMMIT = "8ac86f89123d53c6d4dd27c04ef2ad6aac7cc3d2"
HERE = Path(__file__).parent

app = modal.App("story-voice")
data = modal.Volume.from_name("story-voice", create_if_missing=True)
quota = modal.Dict.from_name("story-voice-quota", create_if_missing=True)
anthropic_secret = modal.Secret.from_name("anthropic")


def _download_models():
    import os
    from huggingface_hub import snapshot_download
    # 只抓推論會用到的檔案(跳過 onnx/trt 加速版與 ttsfrd，省約 0.7GB)
    snapshot_download("MediaTek-Research/BreezyVoice-300M", local_dir="/models/breezy",
                      allow_patterns=["*.yaml", "*.json", "llm.pt", "flow.pt", "hift.pt", "spk2info.pt",
                                      "campplus.onnx", "speech_tokenizer_v1.onnx"])
    os.chdir("/root/BreezyVoice")
    from g2pw import G2PWConverter
    G2PWConverter()  # 下載注音模型到 /root/BreezyVoice/G2PWModel


gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libsndfile1")
    .pip_install("torch==2.11.0", "torchaudio==2.11.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install(
        "conformer==0.3.2", "diffusers", "hydra-core", "HyperPyYAML", "inflect", "librosa", "lightning",
        "omegaconf", "openai-whisper", "soundfile", "onnxruntime-gpu", "opencc-python-reimplemented",
        "g2pw", "transformers", "huggingface_hub", "wetext", "gdown", "wget", "pyarrow", "matplotlib",
        "faiss-cpu", "pyworld", "praat-parselmouth", "torchcrepe", "torchfcpe", "einops", "safetensors",
        "requests", "numba", "scipy", "psutil", "anthropic",
    )
    .run_commands(
        "git clone -q https://github.com/mtkresearch/BreezyVoice.git /root/BreezyVoice",
        f"git -C /root/BreezyVoice checkout -q {BREEZY_COMMIT}",
        "git clone -q https://github.com/diodiogod/TTS-Audio-Suite.git /root/TTS-Audio-Suite",
        f"git -C /root/TTS-Audio-Suite checkout -q {SUITE_COMMIT}",
    )
    .add_local_file(HERE / "scripts" / "patch_breezyvoice.py", "/root/patch_breezyvoice.py", copy=True)
    .run_commands("python /root/patch_breezyvoice.py /root/BreezyVoice")
    .run_function(_download_models)
    .add_local_python_source("story_voice")
)

web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("anthropic", "fastapi[standard]", "tzdata")
    .add_local_python_source("story_voice")
)


@app.cls(gpu="L4", image=gpu_image, volumes={"/data": data}, scaledown_window=SCALEDOWN,
         max_containers=1, timeout=600)
class Narrator:
    @modal.enter()
    def load(self):
        from story_voice.pipeline import StoryVoice
        self.sv = StoryVoice("/data/voice", "/root/BreezyVoice", "/root/TTS-Audio-Suite", "/data/rvc_models",
                             out_dir="/tmp/out", breezy_model="/models/breezy")

    @modal.method()
    def narrate(self, title: str, story: str) -> bytes:
        mp3 = self.sv.from_text(title, story)
        audio = mp3.read_bytes()
        mp3.unlink(missing_ok=True)
        return audio


@app.function(image=web_image, secrets=[anthropic_secret], timeout=900)
def make_story(topic: str, quota_key: str, ip_key: str) -> dict:
    from story_voice.writer import StoryRefused, write_story
    try:
        title, story = write_story(topic)
    except StoryRefused as e:
        _refund(quota_key, ip_key)  # 被擋下的主題不算次數
        return {"ok": False, "error": str(e)}
    audio = Narrator().narrate.remote(title, story)
    return {"ok": True, "title": title, "story": story, "audio": base64.b64encode(audio).decode()}


def _refund(quota_key, ip_key):
    for k in (quota_key, ip_key):
        quota[k] = max(0, quota.get(k, 1) - 1)


@app.function(image=web_image, max_containers=1)
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def web():
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel

    api = FastAPI()
    api.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])

    def today():
        return datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d")

    def client_ip(request: Request):
        fwd = request.headers.get("x-forwarded-for", "")
        return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")

    class StoryRequest(BaseModel):
        topic: str

    @api.get("/api/quota")
    def get_quota():
        return {"remaining": max(0, DAILY_LIMIT - quota.get(f"day:{today()}", 0)), "limit": DAILY_LIMIT}

    @api.post("/api/story")
    def create_story(req: StoryRequest, request: Request):
        topic = " ".join(req.topic.split())
        if not topic:
            raise HTTPException(400, "請輸入故事主題")
        if len(topic) > MAX_TOPIC_CHARS:
            raise HTTPException(400, f"主題請在 {MAX_TOPIC_CHARS} 個字以內")
        day_key = f"day:{today()}"
        ip_key = f"ip:{today()}:{client_ip(request)}"
        used = quota.get(day_key, 0)
        if used >= DAILY_LIMIT:
            raise HTTPException(429, "今天的故事都說完了，明天再來聽吧！")
        if quota.get(ip_key, 0) >= PER_IP_LIMIT:
            raise HTTPException(429, f"每個人每天最多聽 {PER_IP_LIMIT} 個故事，明天再來喔！")
        quota[day_key] = used + 1
        quota[ip_key] = quota.get(ip_key, 0) + 1
        call = make_story.spawn(topic, day_key, ip_key)
        return {"id": call.object_id, "remaining": DAILY_LIMIT - used - 1}

    @api.get("/api/story/{call_id}")
    def get_story(call_id: str):
        try:
            fc = modal.FunctionCall.from_id(call_id)
            result = fc.get(timeout=0)
        except (TimeoutError, modal.exception.TimeoutError):
            return {"status": "pending"}
        except Exception:
            raise HTTPException(500, "產生故事時出了點問題，請再試一次")
        return {"status": "done", **result}

    return api
