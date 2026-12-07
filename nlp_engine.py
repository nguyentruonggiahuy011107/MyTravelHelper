import re
from typing import Any

import torch
from huggingface_hub import HfApi
from transformers import pipeline

MODEL_REGISTRY: dict[str, dict[str, str]] = {
    "sentiment": {
        "task": "text-classification",
        "model_id": "lxyuan/distilbert-base-multilingual-cased-sentiments-student",
        "languages": "Đa ngôn ngữ (Việt, Anh, Trung, ...)",
        "size": "~540 MB",
        "purpose": "Phân tích cảm xúc tổng thể và cảm xúc từng vế (positive / neutral / negative)",
    },
    "zero_shot": {
        "task": "zero-shot-classification",
        "model_id": "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        "languages": "Đa ngôn ngữ (100+ ngôn ngữ, hỗ trợ tiếng Việt)",
        "size": "~560 MB",
        "purpose": "Nhận diện khía cạnh (ABSA), phân loại ý định (Intent) và phát hiện đa chủ đề (Topics)",
    },
    "ner": {
        "task": "token-classification",
        "model_id": "Davlan/distilbert-base-multilingual-cased-ner-hrl",
        "languages": "Đa ngôn ngữ (LOC, ORG, PER, MISC)",
        "size": "~540 MB",
        "purpose": "Trích xuất thực thể địa điểm, tổ chức, tên người kết hợp Regex cho thời gian & tiền tệ",
    },
}

DEFAULT_ASPECTS: list[str] = [
    "giá cả (price)",
    "dịch vụ (service)",
    "phòng ốc (rooms)",
    "đồ ăn (food)",
]

DEFAULT_INTENTS: list[str] = [
    "tìm khách sạn / lưu trú",
    "hỏi đường / di chuyển",
    "gợi ý quán ăn / ẩm thực",
    "tư vấn lịch trình / điểm tham quan",
    "hỏi giá / ngân sách / đặt vé",
]

DEFAULT_TOPICS: list[str] = [
    "lưu trú & khách sạn",
    "ẩm thực & ăn uống",
    "di chuyển & giao thông",
    "giá cả & chi phí",
    "điểm tham quan & trải nghiệm",
    "thái độ phục vụ",
]

DATE_TIME_PATTERN = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?|"
    r"(?:ngày\s+\d{1,2}(?:\s+tháng\s+\d{1,2})?(?:\s+năm\s+\d{4})?)|"
    r"(?:tháng\s+\d{1,2}(?:\s+năm\s+\d{4})?)|"
    r"(?:hôm nay|ngày mai|ngày mốt|cuối tuần|tuần tới|sáng mai|chiều mai|tối nay)|"
    r"(?:tomorrow(?:\s+morning|\s+afternoon|\s+evening)?|today|tonight|this\s+weekend|next\s+week))\b",
    flags=re.IGNORECASE,
)

MONEY_PATTERN = re.compile(
    r"(?:\b\d+(?:[.,]\d+)?\s*(?:triệu|tr|nghìn|ngàn|k|vnd|đ|usd|\$)\b|"
    r"\$\s*\d+(?:[.,]\d+)?)",
    flags=re.IGNORECASE,
)


def _get_device_index() -> int:
    return 0 if torch.cuda.is_available() else -1


def load_hf_pipeline(model_key: str):
    """Khởi tạo pipeline Hugging Face theo khóa trong MODEL_REGISTRY."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Không tìm thấy model_key '{model_key}' trong MODEL_REGISTRY.")

    info = MODEL_REGISTRY[model_key]
    task = info["task"]
    model_id = info["model_id"]
    device = _get_device_index()

    if task == "text-classification":
        return pipeline(
            task=task,
            model=model_id,
            top_k=None,
            device=device,
        )
    if task == "zero-shot-classification":
        return pipeline(
            task=task,
            model=model_id,
            device=device,
        )
    if task == "token-classification":
        return pipeline(
            task=task,
            model=model_id,
            aggregation_strategy="simple",
            device=device,
        )
    raise ValueError(f"Task '{task}' chưa được hỗ trợ.")


def _normalize_sentiment_scores(raw_outputs: Any) -> dict[str, float]:
    """Chuẩn hóa điểm các nhãn cảm xúc về positive / neutral / negative."""
    if isinstance(raw_outputs, list) and raw_outputs and isinstance(raw_outputs[0], list):
        items = raw_outputs[0]
    elif isinstance(raw_outputs, list):
        items = raw_outputs
    else:
        items = []

    scores = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
    for item in items:
        label = str(item.get("label", "")).strip().lower()
        score = float(item.get("score", 0.0))
        if "pos" in label:
            scores["positive"] = max(scores["positive"], score)
        elif "neg" in label:
            scores["negative"] = max(scores["negative"], score)
        elif "neu" in label:
            scores["neutral"] = max(scores["neutral"], score)

    total = sum(scores.values())
    if total > 0:
        for k in scores:
            scores[k] = round(scores[k] / total, 4)
    return scores


def _split_clauses(text: str) -> list[str]:
    """Tách câu review thành các mệnh đề nhỏ để đánh giá ABSA sát hơn."""
    parts = re.split(r"[.!?\n;]+|\b(?:nhưng|tuy nhiên|however|but|although)\b", text, flags=re.IGNORECASE)
    clauses = [p.strip(" ,:-") for p in parts if len(p.strip(" ,:-")) >= 4]
    return clauses if clauses else [text.strip()]


def analyze_sentiment_and_aspects(
    text: str,
    sentiment_pipe,
    zero_shot_pipe,
    aspects: list[str] | None = None,
    aspect_threshold: float = 0.45,
) -> dict[str, Any]:
    """Phân tích cảm xúc tổng thể và cảm xúc theo từng khía cạnh (ABSA)."""
    clean_text = text.strip()
    aspect_labels = aspects if aspects else DEFAULT_ASPECTS

    overall_scores = _normalize_sentiment_scores(sentiment_pipe(clean_text))
    overall_label = max(overall_scores, key=overall_scores.get)
    overall_score = overall_scores[overall_label]

    clauses = _split_clauses(clean_text)
    aspect_details: list[dict[str, Any]] = []

    for clause in clauses:
        zs_res = zero_shot_pipe(
            clause,
            candidate_labels=aspect_labels,
            multi_label=True,
        )
        clause_sent_scores = _normalize_sentiment_scores(sentiment_pipe(clause))
        clause_sent_label = max(clause_sent_scores, key=clause_sent_scores.get)
        clause_sent_score = clause_sent_scores[clause_sent_label]

        for label, score in zip(zs_res["labels"], zs_res["scores"]):
            score_val = float(score)
            if score_val >= aspect_threshold:
                aspect_details.append({
                    "clause": clause,
                    "aspect": label,
                    "aspect_score": round(score_val, 4),
                    "sentiment": clause_sent_label,
                    "sentiment_score": round(clause_sent_score, 4),
                })

    return {
        "overall_label": overall_label,
        "overall_score": overall_score,
        "all_scores": overall_scores,
        "aspect_details": aspect_details,
    }


def classify_intent_and_entities(
    text: str,
    zero_shot_pipe,
    ner_pipe,
    intents: list[str] | None = None,
) -> dict[str, Any]:
    """Phân loại ý định (single-label zero-shot) và trích xuất thực thể (NER + Regex)."""
    clean_text = text.strip()
    intent_labels = intents if intents else DEFAULT_INTENTS

    intent_res = zero_shot_pipe(
        clean_text,
        candidate_labels=intent_labels,
        multi_label=False,
    )
    intent_ranking = [
        {"intent": lbl, "score": round(float(scr), 4)}
        for lbl, scr in zip(intent_res["labels"], intent_res["scores"])
    ]
    top_item = intent_ranking[0] if intent_ranking else {"intent": "unknown", "score": 0.0}

    entities: list[dict[str, Any]] = []
    seen_spans: set[tuple[str, str]] = set()

    ner_res = ner_pipe(clean_text)
    for ent in ner_res:
        word = str(ent.get("word", "")).strip()
        label = str(ent.get("entity_group", ent.get("entity", "ENTITY"))).strip()
        score = round(float(ent.get("score", 0.0)), 4)
        if len(word) >= 2 and (label, word.lower()) not in seen_spans:
            seen_spans.add((label, word.lower()))
            entities.append({
                "text": word,
                "type": label,
                "source": "NER",
                "score": score,
            })

    for m in DATE_TIME_PATTERN.finditer(clean_text):
        val = m.group(0).strip()
        if val and ("TIME/DATE", val.lower()) not in seen_spans:
            seen_spans.add(("TIME/DATE", val.lower()))
            entities.append({
                "text": val,
                "type": "TIME/DATE",
                "source": "Regex",
                "score": 1.0,
            })

    for m in MONEY_PATTERN.finditer(clean_text):
        val = m.group(0).strip()
        if val and ("MONEY/BUDGET", val.lower()) not in seen_spans:
            seen_spans.add(("MONEY/BUDGET", val.lower()))
            entities.append({
                "text": val,
                "type": "MONEY/BUDGET",
                "source": "Regex",
                "score": 1.0,
            })

    return {
        "top_intent": top_item["intent"],
        "top_score": top_item["score"],
        "intent_ranking": intent_ranking,
        "entities": entities,
    }


def detect_topics(
    text: str,
    zero_shot_pipe,
    topics: list[str] | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Phát hiện đa chủ đề (multi-label zero-shot classification) trong văn bản du lịch."""
    clean_text = text.strip()
    topic_labels = topics if topics else DEFAULT_TOPICS

    res = zero_shot_pipe(
        clean_text,
        candidate_labels=topic_labels,
        multi_label=True,
    )
    all_topics = [
        {"topic": lbl, "score": round(float(scr), 4)}
        for lbl, scr in zip(res["labels"], res["scores"])
    ]
    detected_topics = [item for item in all_topics if item["score"] >= threshold]

    return {
        "detected_topics": detected_topics,
        "all_topics": all_topics,
    }


def search_models(
    pipeline_tag: str = "text-classification",
    search: str = "multilingual",
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Tìm kiếm các model miễn phí trên Hugging Face Hub."""
    api = HfApi()
    models = api.list_models(
        pipeline_tag=pipeline_tag,
        search=search if search.strip() else None,
        sort="downloads",
        limit=limit,
    )
    results: list[dict[str, Any]] = []
    for m in models:
        results.append({
            "model_id": getattr(m, "id", ""),
            "downloads": getattr(m, "downloads", 0) or 0,
            "likes": getattr(m, "likes", 0) or 0,
            "pipeline_tag": getattr(m, "pipeline_tag", pipeline_tag) or pipeline_tag,
        })
    results.sort(key=lambda x: x["downloads"], reverse=True)
    return results