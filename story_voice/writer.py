"""用 Claude 依主題寫一篇溫和的床邊故事(繁體中文)。"""
import json

import anthropic

MODEL = "claude-opus-5-5"

SYSTEM = """你是專寫床邊故事的作家，讀者是 3 到 8 歲的孩子，故事會被念出來哄孩子睡覺。

規則：
- 用繁體中文、台灣用語寫，大約 250 到 350 個字，念出來約 1 分鐘。
- 語氣溫柔、節奏慢，結局安心溫暖，最後一句跟孩子說晚安。
- 句子短一點，多用逗號斷句，方便朗讀；可以有簡單對話和狀聲詞。
- 不要出現暴力、恐怖、死亡、成人內容、真實名人或品牌。
- 不要用阿拉伯數字和英文，一律寫成中文。
- 如果主題不適合寫成兒童床邊故事(暴力、色情、仇恨、政治、要你模仿真實人物說話等)，ok 設為 false，並在 reason 用一句話說明，不要寫故事。"""

SCHEMA = {
    "type": "object",
    "properties": {
        "ok": {"type": "boolean"},
        "reason": {"type": "string"},
        "title": {"type": "string"},
        "story": {"type": "string"},
    },
    "required": ["ok", "reason", "title", "story"],
    "additionalProperties": False,
}


class StoryRefused(Exception):
    pass


def write_story(topic: str, client: anthropic.Anthropic | None = None) -> tuple[str, str]:
    """回傳 (標題, 故事內文)；主題不適合時丟出 StoryRefused。"""
    client = client or anthropic.Anthropic()
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        system=SYSTEM,
        messages=[{"role": "user", "content": f"故事主題：{topic.strip()[:100]}"}],
    )
    if response.stop_reason == "refusal":
        raise StoryRefused("這個主題沒辦法寫成床邊故事，換一個試試看。")
    text = next(b.text for b in response.content if b.type == "text")
    data = json.loads(text)
    if not data["ok"]:
        raise StoryRefused(data["reason"] or "這個主題不適合寫成床邊故事。")
    return data["title"].strip(), data["story"].strip()
