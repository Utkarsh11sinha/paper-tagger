"""Streamlit demo: paste a paper (title + abstract) or a Stack Overflow question title,
get suggested tags from both models. The Batch tab tags many texts at once (CSV upload
or one title per line) and lets you download the results as CSV.

Run:  streamlit run app.py
"""
import html
import io
import re

import pandas as pd
import streamlit as st

REPO_URL = "https://github.com/Utkarsh11sinha/paper-tagger"
MAX_BATCH = 2000  # rows per batch

from compare import comparison_markdown
from shared.config import DATASETS, ENABLED_DATASETS
from tagger import load_available

EXAMPLES = {
    "arxiv": ("Vision Transformers for Dense Prediction in Medical Image Segmentation", (
    "We study transformer-based architectures for semantic segmentation of medical images. "
    "Our model replaces the convolutional encoder of a U-Net with a vision transformer and "
    "uses self-attention to capture long-range dependencies between image patches. "
    "Experiments on MRI and CT benchmarks show improved Dice scores over convolutional "
    "baselines while requiring less labelled data through self-supervised pretraining.")),
    "stackoverflow": ("How do I get the selected value of a dropdown list with jQuery?", ""),
}
BATCH_EXAMPLES = {
    "arxiv": ["Quantum error correction with surface codes",
              "Deep reinforcement learning for robot grasping",
              "A survey of large language models for code generation",
              "Differential privacy for federated learning on medical data"],
    "stackoverflow": ["How to connect to a MySQL database from PHP",
                      "Pointer to a pointer in C++",
                      "How do I get the selected value of a dropdown with jQuery?",
                      "How to sort a list of dictionaries by a value in Python",
                      "LINQ query to group a List in C#"],
}

st.set_page_config(
    page_title="Paper & Question Tagger",
    page_icon="🏷️",
    layout="wide",
    menu_items={"Get help": REPO_URL, "Report a bug": f"{REPO_URL}/issues",
                "About": f"Open-source paper and question tagger (MIT license). Code and models: {REPO_URL}"},
)


@st.cache_resource(show_spinner="Loading models...")
def get_taggers(dataset):
    return load_available(dataset=dataset)


def chips(tags):
    spans = "".join(
        f'<span style="display:inline-block;margin:4px 6px 4px 0;padding:6px 12px;'
        f'border-radius:999px;background:rgba(99,102,241,{0.15 + 0.6 * t["score"]:.2f});'
        f'border:1px solid rgba(99,102,241,.6);font-size:0.9rem">'
        f'<b>{html.escape(t["tag"])}</b> · {html.escape(t["name"])} · {t["score"]:.0%}</span>'
        for t in tags
    )
    st.markdown(spans, unsafe_allow_html=True)


def fill_example():
    st.session_state.title, st.session_state.abstract = EXAMPLES[st.session_state.dataset]


def on_dataset_change():
    st.session_state.title = st.session_state.abstract = ""
    st.session_state.pop("batch_result", None)
    st.session_state.batch_text = ""


def fill_batch_example():
    st.session_state.batch_text = "\n".join(BATCH_EXAMPLES[st.session_state.dataset])


# ---------- batch helpers ----------

def read_batch_csv(file) -> pd.DataFrame:
    """Accepts a CSV with a `title` column (and optional `abstract` / `body` and `tags` columns).

    Also accepts the Stack Overflow export format with one row per tag
    (post_id, tag_name, title): rows are grouped back into one row per question,
    and the real tags are kept so the predictions can be checked.
    """
    df = pd.read_csv(file, keep_default_na=False, dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    if "title" not in df.columns:
        raise ValueError(f"the CSV needs a 'title' column (found: {', '.join(df.columns)})")
    if {"post_id", "tag_name"} <= set(df.columns):
        if "tag_position" in df.columns:
            df = df.assign(_pos=pd.to_numeric(df["tag_position"], errors="coerce")).sort_values(["post_id", "_pos"])
        df = (df[df["tag_name"].str.strip() != ""]
              .groupby("post_id", sort=False)
              .agg(title=("title", "first"), actual_tags=("tag_name", list)).reset_index())
    else:
        if "tags" in df.columns:
            df["actual_tags"] = df["tags"].map(lambda s: [t for t in re.split(r"[\s,;|]+", s) if t])
        df["abstract"] = df.get("abstract", df.get("body", ""))
    if "abstract" not in df.columns:
        df["abstract"] = ""
    df = df[(df["title"].str.strip() != "") | (df["abstract"].str.strip() != "")]
    return df.reset_index(drop=True)


def tags_text(tags):
    return ", ".join(f'{t["tag"]} ({t["score"]:.2f})' for t in tags)


def run_batch(df, taggers, top_k, thr):
    keys = list(taggers)
    rows, bar = [], st.progress(0.0, text="Tagging...")
    for i, r in enumerate(df.itertuples(index=False), 1):
        res = {k: taggers[k].suggest(r.title, r.abstract, top_k, thr) for k in keys}
        row = {"title": r.title}
        if r.abstract:
            row["abstract"] = r.abstract[:200] + ("…" if len(r.abstract) > 200 else "")
        for k in keys:
            row[f"{k}_tags"] = tags_text(res[k])
        if len(keys) == 2:
            row["agreed_tags"] = ", ".join(sorted({t["tag"] for t in res["ml"]} & {t["tag"] for t in res["dl"]}))
        actual = getattr(r, "actual_tags", None)
        if isinstance(actual, list):
            row["actual_tags"] = ", ".join(actual)
            for k in keys:
                row[f"{k}_top_tag_correct"] = res[k][0]["tag"] in actual
        rows.append(row)
        if i % 10 == 0 or i == len(df):
            bar.progress(i / len(df), text=f"Tagged {i} / {len(df)}")
    bar.empty()
    return pd.DataFrame(rows)


# ---------- page ----------

with st.sidebar:
    st.header("Settings")
    dataset = st.radio("Dataset", list(ENABLED_DATASETS), key="dataset", on_change=on_dataset_change,
                       format_func=lambda d: DATASETS[d]["title"],
                       help="Each dataset has its own two trained models.")
is_paper = dataset == "arxiv"

st.title("🏷️ Paper & Question Tagger")
if is_paper:
    st.caption("Paste a research paper's title and abstract to get suggested arXiv subject tags. ")
else:
    st.caption("Type a programming question's title to get suggested Stack Overflow tags. ")
st.caption("Two models answer side by side: a classical ML model (TF-IDF + Logistic Regression) "
           f"and a fine-tuned BERT model (MiniLM). Free and open source: [GitHub]({REPO_URL}).")

taggers = get_taggers(dataset)
if not taggers:
    flag = "" if is_paper else f" --dataset {dataset}"
    st.error(f"No trained models for the {DATASETS[dataset]['title']} dataset yet. Train them with "
             f"`python ml_model/train.py{flag}` and `python dl_model/train.py{flag}`.")
    st.stop()

with st.sidebar:
    top_k = st.slider("Maximum tags", 1, 10, 5)
    use_tuned = st.checkbox("Use tuned threshold", value=True,
                            help="The threshold each model picked on the validation set.")
    manual_thr = st.slider("Threshold", 0.05, 0.95, 0.30, 0.05, disabled=use_tuned)
    st.markdown("Models loaded: " + ", ".join(f"**{t.name}** ({t.version})" for t in taggers.values()))
    st.divider()
    st.markdown(
        "**How to use**\n"
        "1. Choose a dataset.\n"
        "2. **Single**: paste a title (and abstract for papers) and click **Suggest tags**.\n"
        "3. **Batch**: upload a CSV or paste one title per line, then click **Tag all**.\n"
        "4. Tags both models agree on are the most reliable.\n\n"
        f"[Source code & models]({REPO_URL}) · MIT license"
    )
thr = None if use_tuned else manual_thr

single_tab, batch_tab = st.tabs(["Single", "Batch"])

with single_tab:
    st.button("Load example", on_click=fill_example)
    title = st.text_input("Paper title" if is_paper else "Question title", key="title", max_chars=500)
    abstract = st.text_area("Abstract" if is_paper else "Question details (optional; the models were trained on titles)",
                            key="abstract", height=200 if is_paper else 100, max_chars=6000)

    if st.button("Suggest tags", type="primary"):
        if not (title.strip() or abstract.strip()):
            st.warning("Enter a title or an abstract first.")
        else:
            results = {key: tagger.suggest(title, abstract, top_k, thr) for key, tagger in taggers.items()}
            cols = st.columns(len(taggers))
            for col, (key, tags) in zip(cols, results.items(), strict=True):
                with col:
                    st.subheader(taggers[key].name)
                    st.caption(f"version {taggers[key].version}")
                    chips(tags)
                    for t in tags:
                        st.progress(t["score"], text=f'{t["tag"]} — {t["score"]:.2f}')
            if len(results) == 2:
                agree = sorted({t["tag"] for t in results["ml"]} & {t["tag"] for t in results["dl"]})
                st.info("Both models agree on: " + (", ".join(agree) if agree else "no tags"))

with batch_tab:
    st.markdown(
        f"Tag up to **{MAX_BATCH}** {'papers' if is_paper else 'questions'} at once, then download the results.\n\n"
        "* **Upload a CSV** with a `title` column"
        + (" (and optionally `abstract`)" if is_paper else "")
        + ". If it also has a `tags` column, or is a Stack Overflow export with one row per tag "
          "(`post_id, tag_name, title`), the real tags are shown and the predictions are checked against them.\n"
        "* **Or paste** one title per line."
    )
    source = st.radio("Input", ["Upload CSV", "Paste titles"], horizontal=True, key="batch_source")
    batch_df, error = None, None
    if source == "Upload CSV":
        upload = st.file_uploader("CSV file", type=["csv"], key="batch_file")
        template = pd.DataFrame({"title": BATCH_EXAMPLES[dataset]} | ({"abstract": ""} if is_paper else {}))
        st.download_button("Download an example CSV", template.to_csv(index=False).encode("utf-8"),
                           file_name=f"example_{dataset}.csv", mime="text/csv")
        if upload is not None:
            try:
                batch_df = read_batch_csv(upload)
            except Exception as exc:  # shown to the user instead of a stack trace
                error = f"Could not read the CSV: {exc}"
    else:
        st.button("Load example titles", on_click=fill_batch_example)
        text = st.text_area("One title per line", key="batch_text", height=200)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if lines:
            batch_df = pd.DataFrame({"title": lines, "abstract": ""})

    if error:
        st.error(error)
    elif batch_df is not None:
        n = len(batch_df)
        if n > MAX_BATCH:
            st.warning(f"{n} rows found; only the first {MAX_BATCH} will be tagged.")
            batch_df = batch_df.head(MAX_BATCH)
        st.caption(f"{len(batch_df)} {'papers' if is_paper else 'questions'} ready.")
        if st.button("Tag all", type="primary"):
            st.session_state.batch_result = (dataset, run_batch(batch_df, taggers, top_k, thr))

    result = st.session_state.get("batch_result")
    if result and result[0] == dataset:
        out = result[1]
        st.subheader(f"Results ({len(out)})")
        checks = [c for c in out.columns if c.endswith("_top_tag_correct")]
        if checks:
            names = {"ml": "ML model", "dl": "BERT model"}
            metric_cols = st.columns(len(checks))
            for col, c in zip(metric_cols, checks, strict=True):
                key = c.split("_")[0]
                col.metric(f"{names.get(key, key)}: top tag correct", f"{out[c].mean():.0%}")
            st.caption("Note: if these rows were also used to train the models, these scores are "
                       "higher than on truly new questions. The honest test-set scores are under *Test-set metrics*.")
        st.dataframe(out, hide_index=True)
        buf = io.StringIO()
        out.to_csv(buf, index=False)
        st.download_button("Download results (CSV)", buf.getvalue().encode("utf-8"),
                           file_name=f"tagged_{dataset}.csv", mime="text/csv", type="primary")

md = comparison_markdown(dataset)
if md:
    with st.expander("Test-set metrics"):
        st.markdown(md)
