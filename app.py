import os
import json
import pickle
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer

from huggingface_hub import InferenceClient

def generate_cited_answer(query, retrieved_chunks):
    client = InferenceClient(
        model="Qwen/Qwen2.5-7B-Instruct",
        token=st.secrets["HF_TOKEN"],
    )
    context = "\n\n".join(
        f"[{r['meeting_date']} | {r['speaker']} | {r['para_range']}]\n{r['text']}"
        for r in retrieved_chunks
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are an RBI Monetary Policy assistant. Answer ONLY using the provided "
                "excerpts. Cite every claim inline using the exact bracketed tag shown. "
                "If the answer is not in the excerpts, say: 'Not found in the indexed RBI documents.'"
            ),
        },
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
    ]
    resp = client.chat_completion(messages=messages, max_tokens=300, temperature=0.1)
    return resp.choices[0].message.content

st.set_page_config(page_title="RBI MPC Policy RAG & Tone Tracker", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = BASE_DIR
VECTORSTORE_DIR = BASE_DIR
EVAL_PATH = os.path.join(BASE_DIR, "eval_results.json")

st.title("RBI Monetary Policy RAG & Hawkish/Dovish Tracker")
st.caption("Open-source hybrid retrieval (BM25 + bge-base-en-v1.5 + RRF) over official RBI MPC Minutes")

@st.cache_resource
def load_retriever():
    embedder = SentenceTransformer("BAAI/bge-base-en-v1.5")
    client = chromadb.PersistentClient(path=VECTORSTORE_DIR)
    collection = client.get_collection("rbi_mpc_minutes")
    with open(os.path.join(VECTORSTORE_DIR, "bm25_index.pkl"), "rb") as f:
        bm25_data = pickle.load(f)
    return embedder, collection, bm25_data["bm25"], bm25_data["chunks"]

def hybrid_retrieve(query, embedder, collection, bm25, chunks, top_k=4, meeting_date=None, speaker=None, rrf_k=60):
    where_clauses = []
    if meeting_date and meeting_date != "All":
        where_clauses.append({"meeting_date": meeting_date})
    if speaker and speaker != "All":
        where_clauses.append({"speaker": speaker})

    where_filter = where_clauses[0] if len(where_clauses) == 1 else (
        {"$and": where_clauses} if len(where_clauses) > 1 else None
    )

    q_emb = embedder.encode(
        f"Represent this sentence for searching relevant passages: {query}",
        normalize_embeddings=True
    ).tolist()

    vec_results = collection.query(
        query_embeddings=[q_emb],
        n_results=min(top_k * 3, collection.count()),
        where=where_filter,
        include=["distances"]
    )
    vec_ids = vec_results["ids"][0] if vec_results["ids"] else []

    allowed_indices = [
        i for i, c in enumerate(chunks)
        if (not meeting_date or meeting_date == "All" or c["meeting_date"] == meeting_date)
        and (not speaker or speaker == "All" or c["speaker"] == speaker)
    ]
    bm25_scores = bm25.get_scores(query.lower().split())
    allowed_scores = sorted([(i, bm25_scores[i]) for i in allowed_indices], key=lambda x: x[1], reverse=True)
    bm25_ids = [chunks[i]["chunk_id"] for i, _ in allowed_scores[: top_k * 3]]

    rrf_scores = {}
    for rank, cid in enumerate(vec_ids):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
    for rank, cid in enumerate(bm25_ids):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)

    ranked_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)[:top_k]
    chunk_map = {c["chunk_id"]: c for c in chunks}
    return [chunk_map[cid] for cid in ranked_ids]

tab1, tab2, tab3 = st.tabs(["Policy Evidence Search", "Hawkish/Dovish Tracker", "Evaluation Metrics"])

with tab1:
    st.subheader("Search Official RBI MPC Minutes with Citations")
    embedder, collection, bm25, chunks = load_retriever()

    col1, col2 = st.columns(2)
    dates = ["All"] + sorted(list({c["meeting_date"] for c in chunks}))
    speakers = ["All"] + sorted(list({c["speaker"] for c in chunks}))
    sel_date = col1.selectbox("Filter by Meeting Date", dates)
    sel_speaker = col2.selectbox("Filter by MPC Member", speakers)

    query = st.text_input("Ask a question:", value="Why did the MPC shift its stance to calibrated tightening?")
    top_k = st.slider("Number of evidence chunks", 1, 6, 4)

    if st.button("Retrieve Evidence") and query:
        results = hybrid_retrieve(query, embedder, collection, bm25, chunks, top_k=top_k, meeting_date=sel_date, speaker=sel_speaker)
        if not results:
            st.warning("Not found in the indexed RBI documents.")
        else:
            if any(k in query.lower() for k in ["names of mpc", "mpc members", "who are the members"]):
                target_chunks = [c for c in chunks if sel_date == "All" or c["meeting_date"] == sel_date]
                members = sorted({c["speaker"] for c in target_chunks if c["speaker"] != "MPC Resolution & Overview"})
                st.success(f"**MPC Members ({sel_date}):**\n\n" + "\n".join(f"- {m}" for m in members))
            else:
                with st.spinner("Generating cited answer..."):
                    answer = generate_cited_answer(query, results)
                st.markdown("### Answer")
                st.write(answer)
            st.markdown("### Retrieved Evidence")
            for i, r in enumerate(results, 1):
                tag = f"[{r['meeting_date']} | {r['speaker']} | {r['para_range']}]"
                with st.expander(f"Rank {i}: {tag}", expanded=(i == 1)):
                    st.write(r["text"])
                    st.caption(f"Repo Rate: {r['repo_rate']}%  |  Stance: {r['stance']}")

with tab2:
    st.subheader("Hawkish / Dovish Tone Index Over Time")
    tone_path = os.path.join(DATA_DIR, "tone_scores.csv")
    if os.path.exists(tone_path):
        df_tone = pd.read_csv(tone_path)
        meeting_agg = df_tone.groupby(["meeting_date", "repo_rate"], as_index=False)["tone_score"].mean()

        fig = go.Figure()
        fig.add_trace(go.Bar(x=meeting_agg["meeting_date"], y=meeting_agg["tone_score"], name="Avg Tone Score (-1 Dovish to +1 Hawkish)"))
        fig.add_trace(go.Scatter(x=meeting_agg["meeting_date"], y=meeting_agg["repo_rate"], name="Repo Rate (%)", yaxis="y2", mode="lines+markers"))
        fig.update_layout(
            yaxis=dict(title="Avg Tone Score", range=[-1, 1]),
            yaxis2=dict(title="Repo Rate (%)", overlaying="y", side="right"),
            legend=dict(orientation="h", y=1.12),
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Member-by-Member Tone Heatmap")
        pivot = df_tone.groupby(["meeting_date", "speaker"])["tone_score"].mean().unstack(fill_value=0).round(2)
        fig_hm = px.imshow(pivot, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
        st.plotly_chart(fig_hm, use_container_width=True)
    else:
        st.info("tone_scores.csv not found yet.")

with tab3:
    st.subheader("Retrieval Evaluation Metrics (Golden Set)")
    if os.path.exists(EVAL_PATH):
        with open(EVAL_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Questions Tested", metrics["num_questions"])
        c2.metric("Hit Rate@3", metrics["hit_rate_at_3"])
        c3.metric("Hit Rate@5", metrics["hit_rate_at_5"])
        c4.metric("MRR", metrics["mrr"])
        st.dataframe(pd.DataFrame(metrics["details"]), use_container_width=True)
    else:
        st.info("eval_results.json not found yet.")
