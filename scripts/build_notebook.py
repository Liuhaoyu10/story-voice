"""產生 colab/story_voice.ipynb(改 notebook 內容時改這裡再重新執行)。"""
import json
from pathlib import Path

REPO = "https://github.com/Liuhaoyu10/story-voice.git"
BREEZY_COMMIT = "d592c9d3e8927a0f53f68616387060dcd32a05ea"
SUITE_COMMIT = "8ac86f89123d53c6d4dd27c04ef2ad6aac7cc3d2"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text, form=False):
    meta = {"cellView": "form"} if form else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


cells = [
    md("""
# 床邊故事產生器

輸入一個主題 → Claude 寫故事 → BreezyVoice 用台灣口音念 → RVC 換成皓宇的聲音。

**第一次用之前：**
1. 上方選單「執行階段 → 變更執行階段類型」選 **T4 GPU**(不要選 TPU)。
2. 把 `voice` 資料夾上傳到 Google Drive 的 `我的雲端硬碟/story-voice/voice/`(裡面有 `voice.pth`、`voice.index`、`ref.wav`、`ref.txt`)。
3. 左邊欄位的 🔑「密鑰」新增 `ANTHROPIC_API_KEY`，並開啟「筆記本存取權」。

之後每次使用：依序執行下面三格。第一格安裝大約 5~10 分鐘，同一次工作階段只要跑一次。
"""),
    code(f"""
#@title 1. 安裝(每次開啟 Colab 跑一次)
import os, subprocess, sys
os.chdir("/content")

def sh(cmd):
    print("$", cmd)
    subprocess.run(cmd, shell=True, check=True)

if not os.path.exists("/content/story-voice"):
    sh("git clone -q {REPO} /content/story-voice")
if not os.path.exists("/content/BreezyVoice"):
    sh("git clone -q https://github.com/mtkresearch/BreezyVoice.git /content/BreezyVoice")
    sh("git -C /content/BreezyVoice checkout -q {BREEZY_COMMIT}")
if not os.path.exists("/content/TTS-Audio-Suite"):
    sh("git clone -q https://github.com/diodiogod/TTS-Audio-Suite.git /content/TTS-Audio-Suite")
    sh("git -C /content/TTS-Audio-Suite checkout -q {SUITE_COMMIT}")

sh(f"{{sys.executable}} /content/story-voice/scripts/patch_breezyvoice.py /content/BreezyVoice")
# 沿用 Colab 內建的 torch，只補裝缺的套件
sh("pip install -q conformer==0.3.2 diffusers hydra-core HyperPyYAML inflect lightning openai-whisper "
   "onnxruntime-gpu opencc-python-reimplemented g2pw wetext faiss-cpu pyworld praat-parselmouth "
   "torchcrepe torchfcpe einops wget gdown anthropic")

import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "沒有 GPU！請改成 T4 GPU 執行階段")
""", form=True),
    code("""
#@title 2. 連接 Google Drive 與載入模型
from google.colab import drive, userdata
import os, sys, time
os.environ["TZ"] = "Asia/Taipei"  # 檔名用台北時間
time.tzset()
drive.mount("/content/drive")
os.environ["ANTHROPIC_API_KEY"] = userdata.get("ANTHROPIC_API_KEY")

VOICE_DIR = "/content/drive/MyDrive/story-voice/voice"  #@param {type:"string"}
OUT_DIR = "/content/drive/MyDrive/story-voice/outputs"  #@param {type:"string"}

sys.path.insert(0, "/content/story-voice")
from story_voice.pipeline import StoryVoice
print("載入模型中(第一次會先下載，約 2~5 分鐘)...")
sv = StoryVoice(VOICE_DIR, "/content/BreezyVoice", "/content/TTS-Audio-Suite", "/content/rvc_models", OUT_DIR)
print("準備完成，可以到下一格產生故事")
""", form=True),
    code("""
#@title 3. 產生故事
主題 = "一隻想學游泳的小雞"  #@param {type:"string"}
相似度 = 0.75  #@param {type:"slider", min:0.3, max:1.0, step:0.05}
#@markdown 相似度越高越像皓宇，但咬字可能比較糊；覺得糊可以調低到 0.5。

from IPython.display import Audio, display
from story_voice.writer import StoryRefused
try:
    title, story, mp3 = sv.from_topic(主題, index_rate=相似度)
    print(f"《{title}》\\n\\n{story}\\n\\n已存到：{mp3}")
    display(Audio(str(mp3)))
except StoryRefused as e:
    print("沒辦法寫這個主題：", e)
""", form=True),
    code("""
#@title (選用) 直接念自己寫的文字
標題 = "我的故事"  #@param {type:"string"}
內容 = "從前從前，有一隻小兔子，最喜歡在月光下散步。"  #@param {type:"string"}
相似度 = 0.75  #@param {type:"slider", min:0.3, max:1.0, step:0.05}

from IPython.display import Audio, display
mp3 = sv.from_text(標題, 內容, index_rate=相似度)
print("已存到：", mp3)
display(Audio(str(mp3)))
""", form=True),
]

nb = {
    "nbformat": 4, "nbformat_minor": 0,
    "metadata": {"colab": {"provenance": [], "gpuType": "T4"}, "accelerator": "GPU",
                 "kernelspec": {"name": "python3", "display_name": "Python 3"},
                 "language_info": {"name": "python"}},
    "cells": cells,
}
out = Path(__file__).resolve().parent.parent / "colab" / "story_voice.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", out)
