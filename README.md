# 床邊故事產生器 story-voice

輸入一個主題，自動產生一段用「我的聲音」念的床邊故事。

```
主題 → Claude 寫故事 → BreezyVoice(台灣口音)念出來 → RVC 換成我的音色 → mp3
```

- 寫故事：Claude API(`claude-opus-5-5`)，主題不適合兒童時會拒絕
- 念故事：[BreezyVoice](https://github.com/mtkresearch/BreezyVoice)(聯發科研究團隊的台灣華語 TTS)
- 換音色：[TTS-Audio-Suite](https://github.com/diodiogod/TTS-Audio-Suite) 內附的 RVC 推論程式(不需要 ComfyUI)

## 在 Colab 上使用

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Liuhaoyu10/story-voice/blob/main/colab/story_voice.ipynb)

1. 執行階段選 **T4 GPU**(這套程式是給 NVIDIA 顯卡用的，TPU 不能跑)
2. 把聲音資料夾上傳到 Google Drive：`我的雲端硬碟/story-voice/voice/`
3. Colab 左側 🔑「密鑰」新增 `ANTHROPIC_API_KEY`
4. 依序執行筆記本的三格

## 聲音資料夾(不在這個 repo 裡)

聲音模型是個人資料，拿到的人可以用你的聲音講任何話，所以**不要上傳到 GitHub**(`.gitignore` 已排除 `voice/`)。

| 檔案 | 內容 |
|---|---|
| `voice.pth` | RVC 聲音模型 |
| `voice.index` | RVC 特徵索引(可省略，效果會差一點) |
| `ref.wav` | BreezyVoice 參考音，10~15 秒，16kHz 以上 |
| `ref.txt` | `ref.wav` 的逐字稿 |

## 在自己電腦上跑

需要 NVIDIA 顯卡、Python 3.12、ffmpeg。先準備好 BreezyVoice 的環境並執行：

```bash
python scripts/patch_breezyvoice.py <BreezyVoice 資料夾>
```

API key 放在專案根目錄的 `.env`(`ANTHROPIC_API_KEY=...`)，然後：

```bash
python -m story_voice.pipeline --topic "一隻想學游泳的小雞" --voice-dir voice --breezy-dir <BreezyVoice> --breezy-python <BreezyVoice 的 python> --suite-dir <TTS-Audio-Suite> --models-dir <暫存模型資料夾>
```

## 檔案

| 路徑 | 用途 |
|---|---|
| `story_voice/writer.py` | Claude 寫故事 |
| `story_voice/tts.py` | 呼叫 BreezyVoice |
| `story_voice/rvc_convert.py` | RVC 換音色 |
| `story_voice/pipeline.py` | 串起整個流程，也是命令列入口 |
| `scripts/patch_breezyvoice.py` | 讓 BreezyVoice 能在新版 PyTorch 上執行的修補 |
| `scripts/build_notebook.py` | 產生 Colab 筆記本 |
| `colab/story_voice.ipynb` | Colab 筆記本 |

## 公開網站版(Modal + GitHub Pages)

- 網頁：`docs/index.html`(GitHub Pages)
- 後端：`modal_app.py`，GPU 用 L4，閒置 2 分鐘自動關機；全站每天最多 20 篇、每人每天 3 篇
- 部署：`python -m modal deploy modal_app.py`(需先建好 Secret `anthropic` 與 Volume `story-voice`，見檔案開頭說明)
