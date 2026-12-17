"""讓官方 BreezyVoice 能在新版 PyTorch / torchaudio(支援 RTX 50 系列與 Colab)上執行。

用法：python scripts/patch_breezyvoice.py <BreezyVoice 資料夾>
可以重複執行，已改過的地方會跳過。
"""
import sys
from pathlib import Path

PATCHES = [
    ("cosyvoice/dataset/processor.py",
     "torchaudio.set_audio_backend('soundfile')\n",
     "if hasattr(torchaudio, 'set_audio_backend'):  # 新版 torchaudio 已移除\n"
     "    torchaudio.set_audio_backend('soundfile')\n"),
    ("cosyvoice/utils/file_utils.py",
     "import json\nimport torchaudio\n",
     "import json\nimport torch\nimport torchaudio\n"),
    ("cosyvoice/utils/file_utils.py",
     "    speech, sample_rate = torchaudio.load(wav)\n    speech = speech.mean(dim=0, keepdim=True)\n",
     "    # 新版 torchaudio.load 需要 torchcodec，改用 soundfile 讀檔\n"
     "    import soundfile as sf\n"
     "    data, sample_rate = sf.read(wav, dtype='float32', always_2d=True)\n"
     "    speech = torch.from_numpy(data.T).mean(dim=0, keepdim=True)\n"),
    ("single_inference.py",
     "    torchaudio.save(output_path, output['tts_speech'], 22050)\n",
     "    import soundfile as sf  # 新版 torchaudio.save 需要 torchcodec\n"
     "    sf.write(output_path, output['tts_speech'].squeeze(0).cpu().numpy(), 22050)\n"),
]

# WeTextProcessing(pynini) 在 Windows / 新版 Python 很難裝，改用 wetext 提供相同介面
SHIM = {
    "shim/tn/__init__.py": "",
    "shim/tn/chinese/__init__.py": "",
    "shim/tn/english/__init__.py": "",
    "shim/tn/chinese/normalizer.py": '''from wetext import Normalizer as _WeText


class Normalizer:
    def __init__(self, remove_erhua=False, full_to_half=False, **_):
        self._n = _WeText(lang="zh", operator="tn", remove_erhua=remove_erhua, full_to_half=full_to_half)

    def normalize(self, text):
        return self._n.normalize(text)
''',
    "shim/tn/english/normalizer.py": '''from wetext import Normalizer as _WeText


class Normalizer:
    def __init__(self, **_):
        self._n = _WeText(lang="en", operator="tn")

    def normalize(self, text):
        return self._n.normalize(text)
''',
}


def main(root: Path):
    for rel, old, new in PATCHES:
        f = root / rel
        src = f.read_text(encoding="utf-8")
        if new in src:
            print("已修補，跳過:", rel)
        elif old in src:
            f.write_text(src.replace(old, new, 1), encoding="utf-8")
            print("修補完成:", rel)
        else:
            raise SystemExit(f"找不到要修補的程式碼，BreezyVoice 可能改版了: {rel}")
    for rel, content in SHIM.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(content, encoding="utf-8")
    print("wetext 轉接層已建立")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
