"""BreezyVoice(台灣口音)：模型只載入一次，之後每篇故事直接用。"""
import os
import sys
from pathlib import Path

DEFAULT_MODEL = "MediaTek-Research/BreezyVoice-300M"


class BreezyEngine:
    def __init__(self, breezy_dir, model=DEFAULT_MODEL):
        breezy_dir = Path(breezy_dir).resolve()
        for p in (breezy_dir / "third_party" / "Matcha-TTS", breezy_dir, breezy_dir / "shim"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        cwd = os.getcwd()
        os.chdir(breezy_dir)  # 注音模型 G2PWModel/ 放在 BreezyVoice 資料夾裡
        try:
            import single_inference as si
            self._si = si
            self.cosyvoice = si.CustomCosyVoice(str(model))
            self.g2p = si.G2PWConverter()
        finally:
            os.chdir(cwd)
        # BreezyVoice 的 utils 套件跟 RVC 外掛的 utils 撞名，載入完就從快取拿掉
        for name in [n for n in sys.modules if n == "utils" or n.startswith("utils.")]:
            del sys.modules[name]

    def synthesize(self, text: str, out_wav, ref_wav, ref_text: str) -> Path:
        self._si.single_inference(str(ref_wav), text, str(out_wav), self.cosyvoice, self.g2p, ref_text)
        return Path(out_wav)
