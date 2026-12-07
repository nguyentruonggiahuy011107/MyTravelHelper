import pandas as pd
import streamlit as st
from nlp_engine import (
    DEFAULT_ASPECTS,
    DEFAULT_INTENTS,
    DEFAULT_TOPICS,
    MODEL_REGISTRY,
    analyze_sentiment_and_aspects,
    classify_intent_and_entities,
    detect_topics,
    load_hf_pipeline,
    search_models,
)

st.set_page_config(
    page_title="MyTravelHelper – Trợ lý Phân tích Du lịch",
    page_icon="✈️",
    layout="wide",
)


@st.cache_resource(max_entries=2, show_spinner="Đang nạp mô hình NLP miễn phí từ Hugging Face...")
def get_cached_pipeline(model_key: str):
    return load_hf_pipeline(model_key)


SAMPLE_REVIEWS = {
    "Review tiếng Việt (trộn khen & chê)": (
        "Phòng khách sạn rất sạch sẽ và view biển đẹp, nhân viên lễ tân cực kỳ nhiệt tình. "
        "Tuy nhiên đồ ăn sáng hơi ít món và giá phòng cuối tuần khá đắt."
    ),
    "Review tiếng Việt (ẩm thực & di chuyển)": (
        "Chuyến đi Đà Lạt rất vui, xe khách chạy đúng giờ nhưng đường đèo hơi xóc. "
        "Khách sạn trung tâm giá hợp lý, buổi tối đi ăn lẩu gà lá é ngon tuyệt."
    ),
    "English Review (mixed sentiment)": (
        "The room was spotless and the staff was very helpful, but the breakfast was cold and overpriced."
    ),
}

SAMPLE_REQUESTS = {
    "Yêu cầu tiếng Việt (khách sạn + thời gian + ngân sách)": (
        "Tìm giúp mình khách sạn gần biển Mỹ Khê ở Đà Nẵng từ ngày 20/12 đến 23/12 với ngân sách 2 triệu."
    ),
    "Yêu cầu tiếng Việt (đường đi & quán ăn)": (
        "Gợi ý quán hải sản ngon ở Nha Trang và cách di chuyển từ sân bay Cam Ranh vào trung tâm."
    ),
    "English Request (transport & destination)": (
        "How do I get from Tan Son Nhat Airport to Ben Thanh Market tomorrow morning?"
    ),
}

SAMPLE_TOPICS_TEXT = {
    "Review đa chủ đề tiếng Việt": (
        "Chuyến đi Đà Lạt rất vui, xe khách chạy đúng giờ nhưng đường đèo hơi xóc. "
        "Khách sạn trung tâm giá hợp lý, buổi tối đi ăn lẩu gà lá é ngon tuyệt."
    ),
    "Review trải nghiệm lưu trú & dịch vụ": (
        "Nhân viên hỗ trợ nhận phòng sớm rất chu đáo, hồ bơi sạch, giá cả hợp lý nhưng gần chợ hơi ồn vào buổi tối."
    ),
    "English Multi-Topic Review": (
        "Great hotel location and friendly staff, affordable price, though street food nearby was a bit pricey."
    ),
}

st.title("✈️ MyTravelHelper – Trợ lý Phân tích Du lịch")
st.caption(
    "Ứng dụng phân tích đánh giá và yêu cầu du lịch chạy local bằng Hugging Face Transformers & Streamlit."
)

with st.sidebar:
    st.header("Mô hình đang sử dụng")
    for key, info in MODEL_REGISTRY.items():
        with st.expander(f"{key} · {info['task']}"):
            st.write(f"**Model ID:** `{info['model_id']}`")
            st.write(f"**Ngôn ngữ:** {info['languages']}")
            st.write(f"**Dung lượng ước tính:** {info['size']}")
            st.write(f"**Vai trò:** {info['purpose']}")

    st.info(
        "App dùng `@st.cache_resource(max_entries=2)` để giữ tối đa 2 pipeline trên bộ nhớ, "
        "giúp chạy ổn định trong giới hạn RAM của Streamlit Community Cloud."
    )

    with st.expander("Khám phá thêm model trên Hugging Face Hub"):
        tag_choice = st.selectbox(
            "Pipeline tag",
            ["text-classification", "zero-shot-classification", "token-classification"],
        )
        kw_choice = st.text_input("Từ khóa tìm kiếm", value="multilingual")
        if st.button("Tìm model", key="btn_hf_search"):
            try:
                found = search_models(pipeline_tag=tag_choice, search=kw_choice, limit=5)
                st.dataframe(pd.DataFrame(found), width="stretch", hide_index=True)
            except Exception as exc:
                st.error(f"Không thể tìm kiếm model lúc này: {exc}")

tab1, tab2, tab3 = st.tabs([
    "1. Cảm xúc & Khía cạnh (ABSA)",
    "2. Ý định & Thực thể (Intent + NER)",
    "3. Nhận diện Chủ đề (Topics)",
])

with tab1:
    st.subheader("Phân tích cảm xúc Review & Aspect-Based Sentiment Analysis")
    preset_t1 = st.selectbox("Chọn mẫu review để test nhanh:", list(SAMPLE_REVIEWS.keys()))
    review_text = st.text_area(
        "Nhập review hoặc đánh giá chuyến đi:",
        value=SAMPLE_REVIEWS[preset_t1],
        height=110,
        key="input_tab1",
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        custom_aspects_str = st.text_input(
            "Các khía cạnh (phân tách bằng dấu phẩy):",
            value=", ".join(DEFAULT_ASPECTS),
        )
    with c2:
        aspect_thresh = st.slider("Ngưỡng nhận diện khía cạnh:", 0.2, 0.9, 0.45, 0.05)

    if st.button("Phân tích cảm xúc", type="primary", key="btn_tab1"):
        if not review_text.strip():
            st.warning("Vui lòng nhập nội dung review.")
        else:
            aspects_list = [a.strip() for a in custom_aspects_str.split(",") if a.strip()]
            sent_pipe = get_cached_pipeline("sentiment")
            zs_pipe = get_cached_pipeline("zero_shot")

            with st.spinner("Đang phân tích cảm xúc tổng thể và từng khía cạnh..."):
                res = analyze_sentiment_and_aspects(
                    review_text,
                    sent_pipe,
                    zs_pipe,
                    aspects=aspects_list,
                    aspect_threshold=aspect_thresh,
                )

            left_col, right_col = st.columns([1, 1.4])
            with left_col:
                st.markdown("#### Cảm xúc tổng thể")
                st.metric(
                    label="Nhãn dự đoán",
                    value=res["overall_label"],
                    delta=f"Độ tin cậy: {res['overall_score'] * 100:.1f}%",
                )
            with right_col:
                st.markdown("#### Phân bố điểm cảm xúc")
                df_scores = pd.DataFrame(
                    [{"label": k, "score": v} for k, v in res["all_scores"].items()]
                )
                st.bar_chart(df_scores.set_index("label")[["score"]], width="stretch")

            st.markdown("#### Chi tiết theo từng khía cạnh (ABSA)")
            if res["aspect_details"]:
                st.dataframe(pd.DataFrame(res["aspect_details"]), width="stretch", hide_index=True)
            else:
                st.info("Không phát hiện khía cạnh nào vượt ngưỡng đã chọn.")

with tab2:
    st.subheader("Phân loại ý định (Intent) & Trích xuất thực thể (NER + Regex)")
    preset_t2 = st.selectbox("Chọn mẫu yêu cầu để test nhanh:", list(SAMPLE_REQUESTS.keys()))
    req_text = st.text_area(
        "Nhập câu hỏi hoặc yêu cầu du lịch:",
        value=SAMPLE_REQUESTS[preset_t2],
        height=110,
        key="input_tab2",
    )

    custom_intents_str = st.text_input(
        "Danh sách ý định (phân tách bằng dấu phẩy):",
        value=", ".join(DEFAULT_INTENTS),
    )

    if st.button("Phân loại ý định & Thực thể", type="primary", key="btn_tab2"):
        if not req_text.strip():
            st.warning("Vui lòng nhập câu hỏi hoặc yêu cầu.")
        else:
            intents_list = [i.strip() for i in custom_intents_str.split(",") if i.strip()]
            zs_pipe = get_cached_pipeline("zero_shot")
            ner_pipe = get_cached_pipeline("ner")

            with st.spinner("Đang phân loại ý định và trích xuất thực thể..."):
                res = classify_intent_and_entities(
                    req_text,
                    zs_pipe,
                    ner_pipe,
                    intents=intents_list,
                )

            st.markdown("#### Ý định chính")
            st.metric(
                label="Intent nổi bật nhất",
                value=res["top_intent"],
                delta=f"Điểm khớp: {res['top_score'] * 100:.1f}%",
            )

            st.markdown("#### Xếp hạng các ý định")
            df_intents = pd.DataFrame(res["intent_ranking"])
            st.bar_chart(df_intents.set_index("intent")[["score"]], width="stretch")

            st.markdown("#### Thực thể trích xuất được (NER + Regex)")
            if res["entities"]:
                st.dataframe(pd.DataFrame(res["entities"]), width="stretch", hide_index=True)
            else:
                st.info("Không tìm thấy thực thể nào trong câu.")

with tab3:
    st.subheader("Nhận diện đa chủ đề trong Review du lịch")
    preset_t3 = st.selectbox("Chọn mẫu review chủ đề để test nhanh:", list(SAMPLE_TOPICS_TEXT.keys()))
    topic_text = st.text_area(
        "Nhập review cần nhận diện chủ đề:",
        value=SAMPLE_TOPICS_TEXT[preset_t3],
        height=120,
        key="input_tab3",
    )

    col_t1, col_t2 = st.columns([2, 1])
    with col_t1:
        custom_topics_str = st.text_input(
            "Danh sách chủ đề (ngăn cách bởi dấu phẩy):",
            value=", ".join(DEFAULT_TOPICS),
        )
    with col_t2:
        topic_thresh = st.slider("Ngưỡng phát hiện chủ đề:", 0.2, 0.9, 0.5, 0.05)

    if st.button("Phát hiện chủ đề", type="primary", key="btn_tab3"):
        if not topic_text.strip():
            st.warning("Vui lòng nhập nội dung review.")
        else:
            topics_list = [t.strip() for t in custom_topics_str.split(",") if t.strip()]
            zs_pipe = get_cached_pipeline("zero_shot")

            with st.spinner("Đang phân tích chủ đề (multi-label)..."):
                res = detect_topics(topic_text, zs_pipe, topics=topics_list, threshold=topic_thresh)

            st.markdown("#### Các chủ đề đã phát hiện")
            if res["detected_topics"]:
                tags = " · ".join(
                    f"`{t['topic']}` ({t['score'] * 100:.0f}%)" for t in res["detected_topics"]
                )
                st.markdown(tags)
            else:
                st.info("Không có chủ đề nào vượt ngưỡng đã chọn.")

            st.markdown("#### Điểm xác suất các chủ đề")
            df_topics = pd.DataFrame(res["all_topics"])
            st.bar_chart(df_topics.set_index("topic")[["score"]], width="stretch")
            st.dataframe(df_topics, width="stretch", hide_index=True)