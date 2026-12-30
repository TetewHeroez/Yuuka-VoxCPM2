"""Style presets, pace/intonation dimensions, and offline JP/ID auto-prosody rules."""

STYLE_PRESETS = {
    "neutral": "",
    "calm_explanatory": "Calm and gentle explanatory speech at a moderate pace",
    "lecture_clear": "Clear, structured teacher voice explaining step by step with steady pacing",
    "serious": "Serious and composed delivery with deliberate pacing",
    "confident": "Confident, articulate, and assured delivery",
    "gentle_warm": "Warm, gentle, and reassuring feminine voice",
    "cheerful": "Bright, cheerful, and friendly tone",
    "curious": "Curious and interested tone with questioning intonation",
    "playful": "Light, playful, and teasing delivery",
    "surprised": "Surprised reaction with expressive rising intonation",
    "embarrassed": "Slightly shy, flustered, and embarrassed delivery",
    "tsundere": "Playfully annoyed delivery with a slightly embarrassed tone",
    "strict_scolding": "Stern, exasperated scolding tone with firm emphasis",
    "pouting": "Slightly sulky, pouting tone",
    "worried": "Concerned, anxious tone with gentle hesitation",
    "excited": "Excited and energetic delivery",
    "tired_sleepy": "Soft, slightly tired and relaxed voice",
    "whisper_asmr": "Very soft, close, gentle whispering voice",
}

PACE_OPTIONS = {
    "auto": "",
    "very_slow": "very slow, unhurried pace",
    "slow": "slow, deliberate pace",
    "normal": "moderate natural pace",
    "fast": "slightly faster, brisk pace",
    "very_fast": "fast, urgent pace",
}

INTONATION_OPTIONS = {
    "auto": "",
    "flat_calm": "steady, calm intonation",
    "natural": "natural conversational intonation",
    "rising_question": "rising questioning intonation",
    "expressive": "lively, expressive pitch variation",
    "emphatic": "firm, emphasized stress on key words",
    "soft_intimate": "soft, gentle, close-mic delivery",
}

_ELLIPSIS = ("...", "…")
_EXCLAIM = ("!", "！")
_QUESTION = ("?", "？")

_QUESTION_CUES = (
    "ですか", "かな", "でしょうか", "なの", "ますか", "でしょう",
    "berapa", "apakah", "kenapa", "mengapa", "bagaimana", "gimana", "kok ", "siapa",
)
_SCOLDING_CUES = (
    "先生", "sensei", "berapa kali", "cek dulu", "kan sudah", "sudah bilang",
    "もう", "べつに", "別に", "ちがう", "違う", "salah", "jangan", "harus teliti",
)
_TSUNDERE_SOFT_CUES = (
    "...", "…", "sudahlah", "べつに", "別に", "bantu", "勘違い", "bukan karena",
)
_EMBARRASSED_CUES = (
    "えっ", "あっ", "あの", "eh", "anu", "malu", "恥ずかし", "照れ", "gugup",
)
_SURPRISED_CUES = (
    "えっ", "あっ", "本当", "ほんとう", "まさか", "serius", "benarkah", "masa", "loh", "wah",
)
_EXCITED_CUES = (
    "すごい", "やった", "うれしい", "嬉しい", "bagus", "hebat", "mantap", "berhasil", "asik", "hore",
)
_SOFT_CUES = (
    "おやすみ", "ゆっくり", "休んで", "お疲れ", "大丈夫", "istirahat", "pelan-pelan", "tenang", "tidur", "bisik",
)
_MATH_CUES = (
    "=", "+", "×", "÷", "per ", "penyebut", "pembilang", "luas", "segitiga",
    "persamaan", "ruas", "rumus", "langkah", "pertama", "jadi ", "maka ",
    "pecahan", "hitung", "jumlah", "kurang", "bagi", "kali",
    "分母", "分子", "面積", "計算", "まず", "したがって", "両辺", "方程式", "三角", "確認",
)


def infer_auto_prosody(text, language="ja"):
    """Rule-based offline JP/ID prosody selector from punctuation and keywords."""
    raw = (text or "").strip()
    low = raw.casefold()
    has_exclaim = any(mark in raw for mark in _EXCLAIM)
    has_question = any(mark in raw for mark in _QUESTION)
    has_ellipsis = any(mark in raw for mark in _ELLIPSIS)

    if (has_exclaim and any(cue in low for cue in _SCOLDING_CUES)) or any(
        cue in low for cue in ("べつに", "別に", "berapa kali", "kan sudah", "sudah bilang")
    ):
        if has_ellipsis or any(cue in low for cue in _TSUNDERE_SOFT_CUES):
            return {
                "style": "tsundere",
                "pace": "fast",
                "intonation": "emphatic",
                "reason": "scolding + softening/ellipsis cues",
            }
        return {
            "style": "strict_scolding",
            "pace": "fast",
            "intonation": "emphatic",
            "reason": "exclamation + scolding cues",
        }

    if has_ellipsis and any(cue in low for cue in _EMBARRASSED_CUES):
        return {
            "style": "embarrassed",
            "pace": "slow",
            "intonation": "soft_intimate",
            "reason": "ellipsis + shy/hesitation cues",
        }

    if (has_exclaim or has_question) and any(cue in low for cue in _SURPRISED_CUES):
        return {
            "style": "surprised",
            "pace": "normal",
            "intonation": "expressive",
            "reason": "surprise cue with exclamation/question",
        }

    if any(cue in low for cue in _EXCITED_CUES) and has_exclaim:
        return {
            "style": "excited",
            "pace": "fast",
            "intonation": "expressive",
            "reason": "excited keyword with exclamation",
        }

    if has_question or any(cue in low for cue in _QUESTION_CUES):
        return {
            "style": "curious",
            "pace": "normal",
            "intonation": "rising_question",
            "reason": "question punctuation or interrogative cue",
        }

    if any(cue in low for cue in _SOFT_CUES):
        return {
            "style": "gentle_warm",
            "pace": "slow",
            "intonation": "soft_intimate",
            "reason": "comforting/soft wording",
        }

    if any(cue in low for cue in _MATH_CUES):
        return {
            "style": "calm_explanatory",
            "pace": "slow" if len(raw) >= 90 else "normal",
            "intonation": "natural",
            "reason": "math/explanatory terminology",
        }

    if has_exclaim:
        return {
            "style": "excited",
            "pace": "fast",
            "intonation": "expressive",
            "reason": "exclamation mark",
        }

    return {
        "style": "neutral",
        "pace": "auto",
        "intonation": "auto",
        "reason": "no strong prosody cue",
    }


def compose_style_instruction(
    text,
    language="ja",
    style="neutral",
    pace="auto",
    intonation="auto",
    custom_instruction=None,
):
    """Build a VoxCPM2 parenthesized style control prompt without hidden edits."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text must be nonempty")
    valid_styles = ("auto", *STYLE_PRESETS)
    if not isinstance(style, str) or style not in valid_styles:
        raise ValueError(f"Unknown style preset: {style}")
    if not isinstance(pace, str) or pace not in PACE_OPTIONS:
        raise ValueError(f"Unknown pace option: {pace}")
    if not isinstance(intonation, str) or intonation not in INTONATION_OPTIONS:
        raise ValueError(f"Unknown intonation option: {intonation}")

    clean_text = text.strip()
    reason = ""

    if custom_instruction is not None:
        if not isinstance(custom_instruction, str) or any(mark in custom_instruction for mark in "()"):
            raise ValueError("Style instruction must not contain parentheses")
        stripped = custom_instruction.strip()
        if stripped:
            return {
                "requested_style": style,
                "style": style,
                "pace": pace,
                "intonation": intonation,
                "style_instruction": stripped,
                "model_input": f"({stripped}){clean_text}",
                "auto_reason": "custom_instruction",
            }
        if style != "auto" and pace == "auto" and intonation == "auto":
            return {
                "requested_style": style,
                "style": style,
                "pace": pace,
                "intonation": intonation,
                "style_instruction": "",
                "model_input": clean_text,
                "auto_reason": "explicit_blank",
            }

    resolved_style = style
    resolved_pace = pace
    resolved_intonation = intonation
    if style == "auto":
        inferred = infer_auto_prosody(clean_text, language=language)
        resolved_style = inferred["style"]
        reason = inferred["reason"]
        if resolved_pace == "auto":
            resolved_pace = inferred["pace"]
        if resolved_intonation == "auto":
            resolved_intonation = inferred["intonation"]

    parts = []
    base = STYLE_PRESETS[resolved_style]
    if base:
        parts.append(base)
    if resolved_pace != "auto":
        pace_text = PACE_OPTIONS[resolved_pace]
        if pace_text and pace_text.casefold() not in base.casefold():
            parts.append(pace_text)
    if resolved_intonation != "auto":
        int_text = INTONATION_OPTIONS[resolved_intonation]
        if int_text and int_text.casefold() not in base.casefold():
            parts.append(int_text)

    instruction = ", ".join(parts).strip()
    if any(mark in instruction for mark in "()"):
        raise ValueError("Style instruction must not contain parentheses")
    model_input = f"({instruction}){clean_text}" if instruction else clean_text
    return {
        "requested_style": style,
        "style": resolved_style,
        "pace": resolved_pace,
        "intonation": resolved_intonation,
        "style_instruction": instruction,
        "model_input": model_input,
        "auto_reason": reason,
    }
