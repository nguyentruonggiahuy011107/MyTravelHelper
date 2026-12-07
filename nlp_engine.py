import re
from typing import Dict, List, Any
from huggingface_hub import HfApi
from transformers import pipeline

MODEL_REGISTRY = {
    "sentiment": {
        "task": "text-classification",
        "model_id": "lxyuan/distilbert-base-multilingual-cased-sentiments-student",
        "languages": "Đa ngôn ngữ (có tiếng Việt, tiếng Anh)",
        "size": "~540 MB",
        "purpose": "Phân tích cảm xúc (Positive / Neutral / Negative)"
    },
    "zero_shot": {
        "task": "zero-shot-classification",
        "model_id": "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
        "languages": "Đa ngôn ngữ (100+ ngôn ngữ, mạnh tiếng Việt)",
        "size": "~560 MB",
        "purpose": "Phân loại Intent, phát hiện Topic và nhận diện Aspect"
    },
    "ner": {
        "task": "token-classification",
        "model_id": "Davlan/distilbert-base-multilingual-cased-ner-hrl",
        "languages": "Đa ngôn ngữ (nhận diện tốt tên riêng, địa danh)",
        "size": "~540 MB",
        "purpose": "Trích xuất thực thể (LOC, ORG, PER)"
    }
}

DEFAULT_ASPECTS = ["giá cả (price)", "dịch vụ (service)", "phòng ốc (rooms)", "đồ ăn (food)"]
DEFAULT_INTENTS = [
    "tìm khách sạn / chỗ ở",
    "đặt tour du lịch",
    "hỏi đường / phương tiện di chuyển",
    "tìm quán ăn / ẩm thực",
    "hỏi địa điểm tham quan / lịch trình",
    "hỏi giá cả / chi phí"
]
DEFAULT_TOPICS = [
    "ẩm thực (food)",
    "lưu trú / khách sạn (accommodation)",
    "giá cả (price)",
    "di chuyển / giao thông (transportation)",
    "dịch vụ / nhân viên (service)",
    "cảnh quan / điểm tham quan (attractions)"
]


def search_models(pipeline_tag: str, search: str = "", limit: int = 5) -> List[Dict[str, Any]]:
    """Tìm kiếm model công khai bằng huggingface_hub (không cần Access Token)."""
    api = HfApi()
    models = api.list_models(
        search=search if search else None,
        filter=pipeline_tag,
        sort="downloads",
        limit=limit
    )
    return [
        {
            "model_id": m.id,
            "downloads": getattr(m, "downloads", 0),
            "likes": getattr(m, "likes", 0),
            "pipeline_tag": getattr(m, "pipeline_tag", pipeline_tag)
        }
        for m in models
    ]


def load_hf_pipeline(model_key: str):
    """Khởi tạo Hugging Face pipeline chạy trên CPU."""
    cfg = MODEL_REGISTRY[model_key]
    kwargs = {"model": cfg["model_id"], "device": -1}
    if model_key == "ner":
        kwargs["aggregation_strategy"] = "simple"
    return pipeline(cfg["task"], **kwargs)


def split_clauses(text: str) -> List[str]:
    """Tách đoạn review thành các vế/câu nhỏ để phục vụ Aspect-Based Sentiment Analysis."""
    pattern = r'[.!?;\n]+|,\s*(?=(?:nhưng|tuy nhiên|còn|nhưng mà|song|but|however|although|while)\b)|,\s+'
    raw_clauses = re.split(pattern, text.strip(), flags=re.IGNORECASE)
    return [c.strip() for c in raw_clauses if len(c.strip()) >= 4]


def analyze_sentiment_and_aspects(
    text: str,
    sentiment_pipe,
    zero_shot_pipe,
    aspects: List[str] = None,
    aspect_threshold: float = 0.45
) -> Dict[str, Any]:
    """Phân tích cảm xúc tổng thể + Aspect-Based Sentiment Analysis (ABSA)."""
    aspects = aspects or DEFAULT_ASPECTS

    overall_scores = sentiment_pipe(text, top_k=None, truncation=True, max_length=512)
    if overall_scores and isinstance(overall_scores[0], list):
        overall_scores = overall_scores[0]
    overall_scores = sorted(overall_scores, key=lambda x: x["score"], reverse=True)
    overall_label = overall_scores[0]["label"]
    overall_conf = overall_scores[0]["score"]

    clauses = split_clauses(text)
    aspect_details = []

    for clause in clauses:
        zs_res = zero_shot_pipe(clause, candidate_labels=aspects, multi_label=False)
        top_aspect = zs_res["labels"][0]
        top_aspect_score = zs_res["scores"][0]

        if top_aspect_score >= aspect_threshold:
            sent_res = sentiment_pipe(clause, truncation=True, max_length=512)[0]
            aspect_details.append({
                "clause": clause,
                "aspect": top_aspect,
                "aspect_score": round(float(top_aspect_score), 4),
                "sentiment": sent_res["label"],
                "sentiment_score": round(float(sent_res["score"]), 4)
            })

    return {
        "overall_label": overall_label,
        "overall_score": round(float(overall_conf), 4),
        "all_scores": {item["label"]: round(float(item["score"]), 4) for item in overall_scores},
        "aspect_details": aspect_details
    }


def extract_regex_entities(text: str) -> List[Dict[str, Any]]:
    """Bổ sung trích xuất thời gian (TIME/DATE) và ngân sách (MONEY) bằng Regex."""
    entities = []

    time_patterns = [
        r'\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b',
        r'\b\d+\s*(?:ngày\s*\d*\s*đêm|ngày|đêm|tuần|tháng|giờ|days?|nights?|weeks?)\b',
        r'\b(?:hôm nay|ngày mai|ngày kia|cuối tuần này|tuần sau|tháng sau|tháng\s+\d{1,2}|sáng mai|tối nay|tomorrow|today|next week|this weekend)\b'
    ]
    money_patterns = [
        r'\b\d+(?:[.,]\d+)?\s*(?:triệu|tr|nghìn|ngàn|k|vnd|vnđ|đồng|usd|\$)\b',
        r'\$\s*\d+(?:[.,]\d+)?\b'
    ]

    for pat in time_patterns:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            entities.append({
                "entity_group": "TIME/DATE",
                "word": m.group(0),
                "score": 1.0,
                "source": "Regex"
            })

    for pat in money_patterns:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            entities.append({
                "entity_group": "MONEY",
                "word": m.group(0),
                "score": 1.0,
                "source": "Regex"
            })

    return entities


def classify_intent_and_entities(
    text: str,
    zero_shot_pipe,
    ner_pipe,
    intents: List[str] = None
) -> Dict[str, Any]:
    """Phân loại ý định (Intent) và trích xuất thực thể (Entity)."""
    intents = intents or DEFAULT_INTENTS

    zs_res = zero_shot_pipe(text, candidate_labels=intents, multi_label=False)
    intent_scores = [
        {"intent": lbl, "score": round(float(sc), 4)}
        for lbl, sc in zip(zs_res["labels"], zs_res["scores"])
    ]

    ner_raw = ner_pipe(text)
    entities = []
    for ent in ner_raw:
        word = ent["word"].strip()
        if word and not word.startswith("##"):
            entities.append({
                "entity_group": ent["entity_group"],
                "word": word,
                "score": round(float(ent["score"]), 4),
                "source": "NER Model"
            })

    entities.extend(extract_regex_entities(text))

    return {
        "top_intent": intent_scores[0]["intent"],
        "top_score": intent_scores[0]["score"],
        "intent_ranking": intent_scores,
        "entities": entities
    }


def detect_topics(
    text: str,
    zero_shot_pipe,
    topics: List[str] = None,
    threshold: float = 0.5
) -> Dict[str, Any]:
    """Nhận diện nhiều chủ đề (multi-label) trong review du lịch."""
    topics = topics or DEFAULT_TOPICS
    zs_res = zero_shot_pipe(text, candidate_labels=topics, multi_label=True)

    all_topics = [
        {
            "topic": lbl,
            "score": round(float(sc), 4),
            "detected": float(sc) >= threshold
        }
        for lbl, sc in zip(zs_res["labels"], zs_res["scores"])
    ]
    detected = [t for t in all_topics if t["detected"]]

    return {
        "detected_topics": detected,
        "all_topics": all_topics
    }