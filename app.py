import gc
import pandas as pd
import streamlit as st
from nlp_engine import (
    MODEL_REGISTRY,
    DEFAULT_ASPECTS,
    DEFAULT_INTENTS,
    DEFAULT_TOPICS,
    load_hf_pipeline,
    analyze_sentiment_and_aspects,
    classify_intent_and_entities,
    detect_topics,
)

st.set_page_config(
    page_title="MyTravelHelper - Trá»£ lĂ½ Du lá»‹ch ThĂ´ng minh",
    page_icon="âœˆï¸",
    layout="wide"
)


@st.cache_resource(max_entries=2, show_spinner="Äang táº£i mĂ´ hĂ¬nh NLP (láº§n Ä‘áº§u sáº½ hÆ¡i lĂ¢u)...")
def get_cached_pipeline(model_key: str):
    gc.collect()
    return load_hf_pipeline(model_key)


def sentiment_badge(label: str) -> str:
    mapping = {
        "positive": "đŸŸ¢ Positive (TĂ­ch cá»±c)",
        "neutral": "đŸŸ¡ Neutral (Trung tĂ­nh)",
        "negative": "đŸ”´ Negative (TiĂªu cá»±c)"
    }
    return mapping.get(label.lower(), label)


with st.sidebar:
    st.title("âœˆï¸ MyTravelHelper")
    st.caption("á»¨ng dá»¥ng phĂ¢n tĂ­ch vÄƒn báº£n du lá»‹ch cháº¡y local báº±ng Hugging Face Transformers & Streamlit.")
    st.divider()
    st.subheader("MĂ´ hĂ¬nh Ä‘ang sá»­ dá»¥ng")
    for key, info in MODEL_REGISTRY.items():
        with st.expander(f"đŸ”¹ {info['task']}"):
            st.markdown(f"**Model:** `{info['model_id']}`")
            st.markdown(f"**NgĂ´n ngá»¯:** {info['languages']}")
            st.markdown(f"**KĂ­ch thÆ°á»›c:** {info['size']}")
            st.markdown(f"**Vai trĂ²:** {info['purpose']}")
    st.info("Máº¹o tá»‘i Æ°u: App dĂ¹ng `@st.cache_resource(max_entries=2)` Ä‘á»ƒ cháº¡y á»•n Ä‘á»‹nh trong giá»›i háº¡n RAM cá»§a Streamlit Cloud.")

st.title("âœˆï¸ MyTravelHelper â€“ Trá»£ lĂ½ PhĂ¢n tĂ­ch Du lá»‹ch")
st.write("Há»— trá»£ phĂ¢n tĂ­ch Ä‘Ă¡nh giĂ¡ chuyáº¿n Ä‘i (Sentiment & ABSA), hiá»ƒu yĂªu cáº§u ngÆ°á»i dĂ¹ng (Intent & Entities) vĂ  phĂ¡t hiá»‡n chá»§ Ä‘á» (Topic Detection).")

tab1, tab2, tab3 = st.tabs([
    "đŸ’¬ 1. Cáº£m xĂºc & KhĂ­a cáº¡nh (ABSA)",
    "đŸ§­ 2. Ă Ä‘á»‹nh & Thá»±c thá»ƒ (Intent + NER)",
    "đŸ·ï¸ 3. Nháº­n diá»‡n Chá»§ Ä‘á» (Topics)"
])

with tab1:
    st.subheader("PhĂ¢n tĂ­ch cáº£m xĂºc Review & Aspect-Based Sentiment Analysis")
    sample_reviews = {
        "Review tiáº¿ng Viá»‡t (trá»™n khen & chĂª)": (
            "PhĂ²ng khĂ¡ch sáº¡n ráº¥t sáº¡ch sáº½ vĂ  view biá»ƒn Ä‘áº¹p, nhĂ¢n viĂªn lá»… tĂ¢n cá»±c ká»³ nhiá»‡t tĂ¬nh. "
            "Tuy nhiĂªn Ä‘á»“ Äƒn sĂ¡ng hÆ¡i Ă­t mĂ³n vĂ  giĂ¡ phĂ²ng cuá»‘i tuáº§n khĂ¡ Ä‘áº¯t."
        ),
        "Review tiáº¿ng Anh (trá»™n khen & chĂª)": (
            "The room was spacious and spotless, and the staff provided amazing service. "
            "However, the food was overpriced and the airport shuttle was late."
        ),
        "Tá»± nháº­p ná»™i dung": ""
    }
    choice1 = st.selectbox("Chá»n máº«u review Ä‘á»ƒ test nhanh:", list(sample_reviews.keys()), key="sample_tab1")
    review_text = st.text_area(
        "Nháº­p Ä‘Ă¡nh giĂ¡ chuyáº¿n Ä‘i:",
        value=sample_reviews[choice1],
        height=120,
        key="input_tab1"
    )

    col_a, col_b = st.columns([2, 1])
    with col_a:
        selected_aspects = st.multiselect(
            "CĂ¡c khĂ­a cáº¡nh (Aspects) cáº§n phĂ¢n tĂ­ch:",
            options=DEFAULT_ASPECTS + ["vá»‹ trĂ­ (location)", "di chuyá»ƒn (transportation)"],
            default=DEFAULT_ASPECTS
        )
    with col_b:
        aspect_thresh = st.slider("NgÆ°á»¡ng khá»›p khĂ­a cáº¡nh:", 0.2, 0.9, 0.45, 0.05)

    if st.button("PhĂ¢n tĂ­ch cáº£m xĂºc", type="primary", key="btn_tab1"):
        if not review_text.strip():
            st.warning("Vui lĂ²ng nháº­p ná»™i dung review.")
        else:
            sent_pipe = get_cached_pipeline("sentiment")
            zs_pipe = get_cached_pipeline("zero_shot")
            with st.spinner("Äang phĂ¢n tĂ­ch cáº£m xĂºc tá»•ng thá»ƒ vĂ  tá»«ng khĂ­a cáº¡nh..."):
                res = analyze_sentiment_and_aspects(
                    review_text, sent_pipe, zs_pipe,
                    aspects=selected_aspects or DEFAULT_ASPECTS,
                    aspect_threshold=aspect_thresh
                )

            c1, c2 = st.columns([1, 2])
            with c1:
                st.metric(
                    label="Cáº£m xĂºc tá»•ng thá»ƒ",
                    value=sentiment_badge(res["overall_label"]),
                    delta=f"Äá»™ tin cáº­y: {res['overall_score']*100:.1f}%"
                )
            with c2:
                score_df = pd.DataFrame(
                    list(res["all_scores"].items()),
                    columns=["Cáº£m xĂºc", "XĂ¡c suáº¥t"]
                ).set_index("Cáº£m xĂºc")
                st.bar_chart(score_df)

            st.markdown("#### Chi tiáº¿t theo tá»«ng khĂ­a cáº¡nh (ABSA)")
            if res["aspect_details"]:
                df_absa = pd.DataFrame(res["aspect_details"])
                df_absa["sentiment"] = df_absa["sentiment"].apply(sentiment_badge)
                df_absa.columns = ["Äoáº¡n trĂ­ch", "KhĂ­a cáº¡nh", "Äá»™ khá»›p khĂ­a cáº¡nh", "Cáº£m xĂºc", "Äá»™ tin cáº­y"]
                st.dataframe(df_absa, width="stretch", hide_index=True)
            else:
                st.info("KhĂ´ng phĂ¡t hiá»‡n khĂ­a cáº¡nh nĂ o vÆ°á»£t ngÆ°á»¡ng lá»c. Báº¡n cĂ³ thá»ƒ háº¡ ngÆ°á»¡ng xuá»‘ng Ä‘á»ƒ xem chi tiáº¿t hÆ¡n.")

with tab2:
    st.subheader("PhĂ¢n loáº¡i Ă½ Ä‘á»‹nh (Intent) & TrĂ­ch xuáº¥t thá»±c thá»ƒ (Entities)")
    sample_requests = {
        "YĂªu cáº§u Ä‘áº·t khĂ¡ch sáº¡n (VN)": "TĂ¬m giĂºp mĂ¬nh khĂ¡ch sáº¡n gáº§n biá»ƒn Má»¹ KhĂª á»Ÿ ÄĂ  Náºµng tá»« ngĂ y 20/12 Ä‘áº¿n 23/12 vá»›i ngĂ¢n sĂ¡ch 2 triá»‡u.",
        "YĂªu cáº§u Ä‘áº·t tour (VN)": "MĂ¬nh muá»‘n Ä‘áº·t tour Ä‘i PhĂº Quá»‘c 3 ngĂ y 2 Ä‘Ăªm vĂ o cuá»‘i tuáº§n nĂ y cho gia Ä‘Ă¬nh.",
        "YĂªu cáº§u há»i Ä‘Æ°á»ng (EN)": "How do I get from Tan Son Nhat Airport to Ben Thanh Market tomorrow morning?",
        "Tá»± nháº­p ná»™i dung": ""
    }
    choice2 = st.selectbox("Chá»n máº«u cĂ¢u yĂªu cáº§u:", list(sample_requests.keys()), key="sample_tab2")
    req_text = st.text_area(
        "Nháº­p yĂªu cáº§u cá»§a ngÆ°á»i dĂ¹ng:",
        value=sample_requests[choice2],
        height=100,
        key="input_tab2"
    )

    if st.button("PhĂ¢n tĂ­ch yĂªu cáº§u", type="primary", key="btn_tab2"):
        if not req_text.strip():
            st.warning("Vui lĂ²ng nháº­p yĂªu cáº§u.")
        else:
            zs_pipe = get_cached_pipeline("zero_shot")
            ner_pipe = get_cached_pipeline("ner")
            with st.spinner("Äang xĂ¡c Ä‘á»‹nh Ă½ Ä‘á»‹nh vĂ  trĂ­ch xuáº¥t thá»±c thá»ƒ..."):
                res = classify_intent_and_entities(req_text, zs_pipe, ner_pipe, intents=DEFAULT_INTENTS)

            st.success(f"**Ă Ä‘á»‹nh dá»± Ä‘oĂ¡n:** {res['top_intent']} â€” Äá»™ tin cáº­y: **{res['top_score']*100:.1f}%**")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Báº£ng xáº¿p háº¡ng cĂ¡c Ă Ä‘á»‹nh (Intent)")
                df_intent = pd.DataFrame(res["intent_ranking"]).set_index("intent")
                st.bar_chart(df_intent)
            with col2:
                st.markdown("#### Thá»±c thá»ƒ trĂ­ch xuáº¥t Ä‘Æ°á»£c (Entities)")
                if res["entities"]:
                    df_ent = pd.DataFrame(res["entities"])
                    df_ent.columns = ["Loáº¡i thá»±c thá»ƒ", "GiĂ¡ trá»‹", "Äá»™ tin cáº­y", "Nguá»“n"]
                    st.dataframe(df_ent, width="stretch", hide_index=True)
                else:
                    st.info("ChÆ°a phĂ¡t hiá»‡n thá»±c thá»ƒ nĂ o (Ä‘á»‹a Ä‘iá»ƒm, tá»• chá»©c, thá»i gian, ngĂ¢n sĂ¡ch).")

with tab3:
    st.subheader("Nháº­n diá»‡n cĂ¡c chá»§ Ä‘á» (Topics) trong Review du lá»‹ch")
    sample_topic_text = (
        "Chuyáº¿n Ä‘i ÄĂ  Láº¡t ráº¥t vui, xe khĂ¡ch cháº¡y Ä‘Ăºng giá» nhÆ°ng Ä‘Æ°á»ng Ä‘Ă¨o hÆ¡i xĂ³c. "
        "KhĂ¡ch sáº¡n trung tĂ¢m giĂ¡ há»£p lĂ½, buá»•i tá»‘i Ä‘i Äƒn láº©u gĂ  lĂ¡ Ă© vĂ  bĂ¡nh trĂ¡ng nÆ°á»›ng ngon tuyá»‡t."
    )
    topic_text = st.text_area(
        "Nháº­p review cáº§n nháº­n diá»‡n chá»§ Ä‘á»:",
        value=sample_topic_text,
        height=120,
        key="input_tab3"
    )

    col_t1, col_t2 = st.columns([2, 1])
    with col_t1:
        custom_topics_str = st.text_input(
            "Danh sĂ¡ch chá»§ Ä‘á» (ngÄƒn cĂ¡ch bá»Ÿi dáº¥u pháº©y):",
            value=", ".join(DEFAULT_TOPICS)
        )
    with col_t2:
        topic_thresh = st.slider("NgÆ°á»¡ng phĂ¡t hiá»‡n chá»§ Ä‘á»:", 0.2, 0.9, 0.5, 0.05)

    if st.button("PhĂ¡t hiá»‡n chá»§ Ä‘á»", type="primary", key="btn_tab3"):
        if not topic_text.strip():
            st.warning("Vui lĂ²ng nháº­p ná»™i dung review.")
        else:
            topics_list = [t.strip() for t in custom_topics_str.split(",") if t.strip()]
            zs_pipe = get_cached_pipeline("zero_shot")
            with st.spinner("Äang phĂ¢n tĂ­ch chá»§ Ä‘á» (multi-label)..."):
                res = detect_topics(topic_text, zs_pipe, topics=topics_list, threshold=topic_thresh)

            st.markdown("#### CĂ¡c chá»§ Ä‘á» Ä‘Æ°á»£c phĂ¡t hiá»‡n")
            if res["detected_topics"]:
                tags = "  ".join([f"`{t['topic']} ({t['score']*100:.0f}%)`" for t in res["detected_topics"]])
                st.markdown(tags)
            else:
                st.info("KhĂ´ng cĂ³ chá»§ Ä‘á» nĂ o vÆ°á»£t ngÆ°á»¡ng lá»c.")

            st.markdown("#### Äiá»ƒm xĂ¡c suáº¥t tá»«ng chá»§ Ä‘á»")
            df_topics = pd.DataFrame(res["all_topics"])
            st.bar_chart(df_topics.set_index("topic")[["score"]])
            st.dataframe(df_topics, width="stretch", hide_index=True)
