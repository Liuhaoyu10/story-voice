"""不經過 ComfyUI，直接用 TTS-Audio-Suite 內附的 RVC 推論程式把聲音換成皓宇的音色。"""
import os
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf


def _setup(suite_dir: Path, models_dir: Path):
    # RVC 程式碼會 import ComfyUI 的 folder_paths，這裡給它一個假的
    if "folder_paths" not in sys.modules:
        fp = types.ModuleType("folder_paths")
        fp.models_dir = str(models_dir)
        fp.get_folder_paths = lambda *_a, **_k: [str(models_dir)]
        sys.modules["folder_paths"] = fp
    if str(suite_dir) not in sys.path:
        sys.path.insert(0, str(suite_dir))
    # 先載入外掛自己的 utils 套件，避免被 RVC 內部同名的 lib/utils.py 蓋掉(跟 ComfyUI 的載入順序一樣)
    import utils.device  # noqa: F401
    import utils.downloads.model_downloader  # noqa: F401


class RVCConverter:
    def __init__(self, suite_dir, models_dir, model_path, index_path=None):
        _setup(Path(suite_dir), Path(models_dir))
        argv, sys.argv = sys.argv, sys.argv[:1]  # RVC 的 config 會解析命令列參數
        try:
            from engines.rvc.minimal_reference_wrapper import MinimalRVCWrapper
            import engines.rvc.impl.config  # noqa: F401
        finally:
            sys.argv = argv
        self.wrapper = MinimalRVCWrapper()
        self.model_path = str(model_path)
        self.index_path = str(index_path) if index_path else None

    def convert(self, in_wav, out_wav, index_rate=0.75, protect=0.33, rms_mix_rate=0.25, out_sr=44100):
        audio, sr = sf.read(str(in_wav), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        result = self.wrapper.convert_voice(
            audio, sr, self.model_path, self.index_path,
            f0_method="rmvpe", index_rate=index_rate, protect=protect,
            rms_mix_rate=rms_mix_rate, resample_sr=out_sr,
        )
        if result is None:
            raise RuntimeError("RVC 轉換失敗，請看上方的錯誤訊息")
        out_audio, out_rate = result
        sf.write(str(out_wav), np.asarray(out_audio).squeeze(), out_rate)
        return out_wav


if __name__ == "__main__":
    suite, models, model, index, src, dst = sys.argv[1:7]
    RVCConverter(suite, models, model, index).convert(src, dst)
    print("saved", dst)
