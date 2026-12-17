"""呼叫 BreezyVoice(台灣口音)把故事念出來。"""
import os
import subprocess
import sys
from pathlib import Path


def synthesize(text: str, out_wav: Path, breezy_dir: Path, ref_wav: Path, ref_text: str,
               python: str = sys.executable) -> Path:
    breezy_dir = Path(breezy_dir)
    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONPATH": os.pathsep.join([
            str(breezy_dir / "shim"), str(breezy_dir), str(breezy_dir / "third_party" / "Matcha-TTS"),
        ]),
    }
    cmd = [
        python, "single_inference.py",
        "--speaker_prompt_audio_path", str(ref_wav),
        "--speaker_prompt_text_transcription", ref_text,
        "--content_to_synthesize", text,
        "--output_path", str(Path(out_wav).resolve()),
    ]
    proc = subprocess.run(cmd, cwd=breezy_dir, env=env, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not Path(out_wav).exists():
        raise RuntimeError("BreezyVoice 生成失敗：\n" + proc.stdout[-2000:] + proc.stderr[-3000:])
    return Path(out_wav)
