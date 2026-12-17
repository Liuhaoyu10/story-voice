"""主題 → Claude 寫故事 → BreezyVoice 念 → RVC 換成皓宇音色 → mp3。

聲音檔資料夾(VOICE_DIR)需要放：
  voice.pth      RVC 聲音模型
  voice.index    RVC 特徵索引(可省略，但效果會差一點)
  ref.wav        BreezyVoice 參考音(10~15 秒)
  ref.txt        ref.wav 的逐字稿
"""
import argparse
import os
import re
import subprocess
import time
from pathlib import Path

from .rvc_convert import RVCConverter
from .tts import DEFAULT_MODEL, BreezyEngine
from .writer import write_story


class StoryVoice:
    def __init__(self, voice_dir, breezy_dir, suite_dir, models_dir, out_dir="outputs", breezy_model=DEFAULT_MODEL):
        self.voice_dir = Path(voice_dir).resolve()
        self.out_dir = Path(out_dir).resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        t = time.time()
        self.breezy = BreezyEngine(breezy_dir, breezy_model)  # 要比 RVC 先載入(utils 撞名)
        index = self.voice_dir / "voice.index"
        self.rvc = RVCConverter(suite_dir, models_dir, self.voice_dir / "voice.pth",
                                index if index.exists() else None)
        self.ref_wav = self.voice_dir / "ref.wav"
        self.ref_text = (self.voice_dir / "ref.txt").read_text(encoding="utf-8").strip()
        print(f"[計時] 載入模型 {time.time() - t:.0f} 秒")

    def from_text(self, title: str, story: str, index_rate=0.75) -> Path:
        stem = time.strftime("%Y%m%d-%H%M%S") + "_" + re.sub(r'[\\/:*?"<>|\s]', "", title)[:20]
        raw = self.out_dir / f"{stem}_raw.wav"
        converted = self.out_dir / f"{stem}_rvc.wav"
        mp3 = self.out_dir / f"{stem}.mp3"
        t = time.time()
        self.breezy.synthesize(story, raw, self.ref_wav, self.ref_text)
        t2 = time.time()
        self.rvc.convert(raw, converted, index_rate=index_rate)
        print(f"[計時] BreezyVoice {t2 - t:.0f} 秒，RVC {time.time() - t2:.0f} 秒")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(converted), "-b:a", "192k", str(mp3)], check=True)
        (self.out_dir / f"{stem}.txt").write_text(f"{title}\n\n{story}\n", encoding="utf-8")
        raw.unlink(missing_ok=True)
        converted.unlink(missing_ok=True)
        return mp3

    def from_topic(self, topic: str, index_rate=0.75) -> tuple[str, str, Path]:
        t = time.time()
        title, story = write_story(topic)
        print(f"[計時] Claude 寫故事 {time.time() - t:.0f} 秒")
        return title, story, self.from_text(title, story, index_rate=index_rate)


def _load_dotenv(path=Path(__file__).resolve().parent.parent / ".env"):
    # 本機用：從專案根目錄的 .env 讀 ANTHROPIC_API_KEY(Colab 改用「密鑰」)
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            if sep and key.strip() and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main():
    _load_dotenv()
    p = argparse.ArgumentParser(description="床邊故事產生器")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--topic", help="故事主題，交給 Claude 寫")
    src.add_argument("--text", help="直接念這段文字(不呼叫 Claude)")
    p.add_argument("--title", default="故事")
    p.add_argument("--voice-dir", required=True)
    p.add_argument("--breezy-dir", required=True)
    p.add_argument("--breezy-model", default=DEFAULT_MODEL)
    p.add_argument("--suite-dir", required=True)
    p.add_argument("--models-dir", required=True)
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--again", help="(測試用)再念一段文字")
    a = p.parse_args()
    sv = StoryVoice(a.voice_dir, a.breezy_dir, a.suite_dir, a.models_dir, a.out_dir, a.breezy_model)
    if a.topic:
        title, story, mp3 = sv.from_topic(a.topic)
        print(title, "\n", story)
    else:
        mp3 = sv.from_text(a.title, a.text)
    print("saved", mp3)
    if a.again:  # 測試用：同一次執行再念一篇，看模型留在記憶體裡的速度
        print("saved", sv.from_text(a.title + "2", a.again))


if __name__ == "__main__":
    main()
