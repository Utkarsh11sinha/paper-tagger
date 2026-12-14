"""Streamlit web app: suggested tags for a research paper (arXiv) or a programming
question (Stack Overflow), from two models side by side.

Tabs:
    Single   type a title (and abstract for papers); results update as you type (on Enter)
    Batch    tag many titles at once (CSV upload or one per line), filter, chart, download
    Models   test-set scores of both models, as a chart and a table

The settings sidebar starts closed; open it with the » button at the top left.

Run:  streamlit run app.py
"""
import html
import io
import re

import pandas as pd
import streamlit as st

from shared.config import DATASETS, ENABLED_DATASETS, dl_versions_dir, ml_versions_dir
from shared.registry import version_info
from tagger import load_available

REPO_URL = "https://github.com/Utkarsh11sinha/paper-tagger"
MAX_BATCH = 2000  # rows per batch
MODEL_NAMES = {"ml": "ML model", "dl": "BERT model"}
MODEL_DETAILS = {"ml": "TF-IDF + Logistic Regression", "dl": "fine-tuned MiniLM (BERT)"}

# Clickable examples: label -> (title, abstract)
EXAMPLES = {
    "stackoverflow": {
        "MySQL from PHP": ("How to connect to a MySQL database from PHP", ""),
        "jQuery dropdown": ("How do I get the selected value of a dropdown list with jQuery?", ""),
        "C++ pointers": ("Pointer to a pointer in C++", ""),
        "Python sorting": ("How to sort a list of dictionaries by a value in Python", ""),
        "C# LINQ": ("LINQ query to group a List in C#", ""),
    },
    "arxiv": {
        "Medical imaging": ("Vision Transformers for Dense Prediction in Medical Image Segmentation",
                            "We study transformer-based architectures for semantic segmentation of medical images. "
                            "Our model replaces the convolutional encoder of a U-Net with a vision transformer and "
                            "uses self-attention to capture long-range dependencies between image patches."),
        "Quantum computing": ("Quantum error correction with surface codes",
                              "We analyse logical error rates of surface codes under circuit-level noise "
                              "and propose a faster decoder for fault-tolerant quantum computation."),
        "Robotics": ("Deep reinforcement learning for robot grasping",
                     "We train a robotic arm to grasp unseen objects using deep reinforcement learning in "
                     "simulation and transfer the policy to a real robot."),
        "Security": ("Differential privacy for federated learning on medical data",
                     "We protect patient data in federated training with differential privacy and study "
                     "the trade-off between privacy budget and model accuracy."),
    },
}
BATCH_EXAMPLES = {d: [t for t, _ in ex.values()] for d, ex in EXAMPLES.items()}

st.set_page_config(
    page_title="Paper & Question Tagger",
    page_icon="🏷️",
    layout="wide",
    initial_sidebar_state="collapsed",   # settings stay hidden until the user opens them
    menu_items={"Get help": REPO_URL, "Report a bug": f"{REPO_URL}/issues",
                "About": f"Open-source paper and question tagger (MIT license). Code and models: {REPO_URL}"},
)

st.markdown("""
<style>
  .tag-chip {display:inline-block;margin:4px 6px 4px 0;padding:6px 12px;border-radius:999px;
             border:1px solid rgba(99,102,241,.6);font-size:.92rem;transition:transform .15s}
  .tag-chip:hover {transform:scale(1.06)}
  .agree-chip {border-color:rgba(34,197,94,.9)}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading models...")
def get_taggers(dataset):
    return load_available(dataset=dataset)


# ---------- state helpers ----------

def on_dataset_change():
    if st.session_state.dataset is None:          # clicked the selected option again: keep it
        st.session_state.dataset = st.session_state.get("last_dataset", ENABLED_DATASETS[0])
        return
    st.session_state.last_dataset = st.session_state.dataset
    st.session_state.title = st.session_state.abstract = ""
    st.session_state.batch_text = ""
    st.session_state.pop("batch_result", None)


def use_example(dataset):
    label = st.session_state.get(f"example_{dataset}")
    if label:
        st.session_state.title, st.session_state.abstract = EXAMPLES[dataset][label]


def clear_single():
    st.session_state.title = st.session_state.abstract = ""


def fill_batch_example():
    st.session_state.batch_text = "\n".join(BATCH_EXAMPLES[st.session_state.dataset])


def remember(dataset, title, results):
    history = st.session_state.setdefault("history", [])
    row = {"Dataset": DATASETS[dataset]["title"], "Title": title}
    if history and history[0]["Title"] == title and history[0]["Dataset"] == row["Dataset"]:
        return
    for key, tags in results.items():
        row[MODEL_NAMES[key]] = ", ".join(t["tag"] for t in tags)
    history.insert(0, row)
    del history[20:]


# ---------- display helpers ----------

def chips(tags, agreed=()):
    spans = "".join(
        f'<span class="tag-chip{" agree-chip" if t["tag"] in agreed else ""}" '
        f'style="background:rgba(99,102,241,{0.12 + 0.55 * t["score"]:.2f})" title="{t["score"]:.1%} confident">'
        f'<b>{html.escape(t["tag"])}</b>'
        + (f' · {html.escape(t["name"])}' if t["name"] != t["tag"] else "")
        + f' · {t["score"]:.0%}</span>'
        for t in tags
    )
    st.markdown(spans, unsafe_allow_html=True)


def score_chart(title, abstract, taggers, results):
    """Bar chart: each model's score for every tag that any model suggested."""
    tags = list(dict.fromkeys(t["tag"] for tags in results.values() for t in tags))
    data = {}
    for key, tagger in taggers.items():
        probs = dict(zip(tagger.labels, tagger.predict_proba(title, abstract), strict=True))
        data[MODEL_NAMES[key]] = [float(probs.get(t, 0.0)) for t in tags]
    df = pd.DataFrame(data, index=pd.Index(tags, name="tag"))
    st.bar_chart(df, horizontal=True, stack=False, height=max(160, 46 * len(tags)),
                 x_label="", y_label="confidence")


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
            row[f"{k}_top_tag"] = res[k][0]["tag"]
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


def model_scores(dataset):
    """Test-set metrics of the production versions, one column per model."""
    rows = {}
    for key, folder in (("ml", ml_versions_dir(dataset)), ("dl", dl_versions_dir(dataset))):
        try:
            info = version_info(folder)
        except FileNotFoundError:
            continue
        m = info["test_metrics"]
        rows[f"{MODEL_NAMES[key]} ({info['version']})"] = {
            "Top tag correct": m["precision@1"], "True tags in top 3": m["recall@3"],
            "Micro F1": m["micro_f1"], "Macro F1": m["macro_f1"], "Exact match": m["exact_match"],
        }
    return pd.DataFrame(rows)


# ---------- page ----------

if len(ENABLED_DATASETS) > 1:
    st.session_state.setdefault("dataset", ENABLED_DATASETS[0])
    st.session_state.setdefault("last_dataset", st.session_state.dataset)

head, switch = st.columns([3, 2], vertical_alignment="bottom")
with head:
    st.title("🏷️ Paper & Question Tagger")
with switch:
    if len(ENABLED_DATASETS) > 1:
        st.segmented_control("What do you want to tag?", list(ENABLED_DATASETS), key="dataset",
                             format_func=lambda d: {"arxiv": "📄 Research paper",
                                                    "stackoverflow": "💻 Programming question"}.get(d, d),
                             on_change=on_dataset_change)
dataset = st.session_state.get("dataset") or ENABLED_DATASETS[0]
is_paper = dataset == "arxiv"

st.caption(("Paste a research paper's title and abstract to get suggested arXiv subject tags."
            if is_paper else "Type a programming question's title to get suggested Stack Overflow tags.")
           + " Two models answer side by side: a classical ML model and a fine-tuned BERT model. "
           "⚙️ More settings: open the sidebar with the **»** button at the top left.")

taggers = get_taggers(dataset)
if not taggers:
    flag = "" if is_paper else f" --dataset {dataset}"
    st.error(f"No trained models for the {DATASETS[dataset]['title']} dataset yet. Train them with "
             f"`python ml_model/train.py{flag}` and `python dl_model/train.py{flag}`.")
    st.stop()

with st.sidebar:
    st.header("⚙️ Settings")
    top_k = st.slider("Maximum tags per model", 1, 10, 5)
    use_tuned = st.toggle("Use each model's tuned threshold", value=True,
                          help="The minimum confidence each model picked on validation data.")
    manual_thr = st.slider("Minimum confidence", 0.05, 0.95, 0.30, 0.05, disabled=use_tuned)
    show_chart = st.toggle("Show confidence chart", value=True)
    st.divider()
    st.markdown("**Models loaded**\n\n" + "\n".join(
        f"* {MODEL_NAMES[k]}: {MODEL_DETAILS[k]} ({t.version})" for k, t in taggers.items()))
    st.divider()
    st.markdown(
        "**How to use**\n"
        "1. Choose *Research paper* or *Programming question* at the top.\n"
        "2. **Single**: type a title (or click an example) and press **Enter**.\n"
        "3. **Batch**: upload a CSV or paste one title per line, then **Tag all**.\n"
        "4. Green tags = both models agree: the most reliable.\n\n"
        f"[Source code & models]({REPO_URL}) · MIT license"
    )
thr = None if use_tuned else manual_thr

single_tab, batch_tab, models_tab = st.tabs(["🔎 Single", "📋 Batch", "📊 Models"])

# ----- Single -----
with single_tab:
    st.pills("Try an example", list(EXAMPLES[dataset]), key=f"example_{dataset}",
             on_change=use_example, args=(dataset,))
    title = st.text_input("Paper title" if is_paper else "Question title", key="title", max_chars=500,
                          placeholder=("e.g. Quantum error correction with surface codes" if is_paper
                                       else "e.g. How to connect to a MySQL database from PHP"))
    abstract = st.text_area(
        "Abstract" if is_paper else "Question details (optional; the models were trained on titles)",
        key="abstract", height=150 if is_paper else 80, max_chars=6000,
        placeholder="Paste the abstract for better results" if is_paper else "")
    b1, b2, _ = st.columns([2, 1, 5])
    b1.button("Suggest tags", type="primary")
    b2.button("Clear", on_click=clear_single)

    if title.strip() or abstract.strip():
        with st.spinner("Tagging..."):
            results = {key: tagger.suggest(title, abstract, top_k, thr) for key, tagger in taggers.items()}
        agreed = (sorted({t["tag"] for t in results["ml"]} & {t["tag"] for t in results["dl"]})
                  if len(results) == 2 else [])
        remember(dataset, title or abstract[:80], results)

        cols = st.columns(len(results))
        for col, (key, tags) in zip(cols, results.items(), strict=True):
            with col, st.container(border=True):
                st.markdown(f"#### {MODEL_NAMES[key]}")
                st.caption(f"{MODEL_DETAILS[key]} · version {taggers[key].version}")
                best = tags[0]
                st.metric(f'Top tag · {best["score"]:.0%} confident', best["tag"])
                chips(tags, agreed)
        if len(results) == 2:
            if agreed:
                st.success("✅ Both models agree on: **" + ", ".join(agreed) + "**")
            else:
                st.warning("The models disagree; treat these tags with care.")
        if show_chart:
            with st.expander("📈 Confidence per tag, both models", expanded=True):
                score_chart(title, abstract, taggers, results)

        st.caption("Were these tags helpful?")
        if st.feedback("thumbs", key=f"fb_{dataset}_{hash((title, abstract))}") is not None:
            st.toast("Thanks for the feedback!", icon="🙏")
    else:
        st.info("👆 Type a title and press **Enter**, or click an example above.")

    if st.session_state.get("history"):
        with st.expander(f"🕘 Recent searches ({len(st.session_state.history)})"):
            st.dataframe(pd.DataFrame(st.session_state.history), hide_index=True)
            if st.button("Clear history"):
                st.session_state.history = []
                st.rerun()

# ----- Batch -----
with batch_tab:
    st.markdown(
        f"Tag up to **{MAX_BATCH}** {'papers' if is_paper else 'questions'} at once, then explore and download the results.\n\n"
        "* **Upload a CSV** with a `title` column"
        + (" (and optionally `abstract`)" if is_paper else "")
        + ". If it also has a `tags` column, or is a Stack Overflow export with one row per tag "
          "(`post_id, tag_name, title`), the app checks the predictions against the real tags.\n"
        "* **Or paste** one title per line."
    )
    source = st.segmented_control("Input", ["Upload CSV", "Paste titles"], default="Paste titles",
                                  key="batch_source") or "Paste titles"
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
        text = st.text_area("One title per line", key="batch_text", height=180)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if lines:
            batch_df = pd.DataFrame({"title": lines, "abstract": ""})

    if error:
        st.error(error)
    elif batch_df is not None:
        if len(batch_df) > MAX_BATCH:
            st.warning(f"{len(batch_df)} rows found; only the first {MAX_BATCH} will be tagged.")
            batch_df = batch_df.head(MAX_BATCH)
        st.caption(f"{len(batch_df)} {'papers' if is_paper else 'questions'} ready.")
        if st.button("Tag all", type="primary"):
            st.session_state.batch_result = (dataset, run_batch(batch_df, taggers, top_k, thr))
            st.toast(f"Tagged {len(batch_df)} {'papers' if is_paper else 'questions'}", icon="✅")

    result = st.session_state.get("batch_result")
    if result and result[0] == dataset:
        out = result[1]
        keys = [k for k in ("ml", "dl") if f"{k}_top_tag" in out.columns]
        st.subheader(f"Results ({len(out)})")

        checks = [c for c in out.columns if c.endswith("_top_tag_correct")]
        if checks:
            metric_cols = st.columns(len(checks))
            for col, c in zip(metric_cols, checks, strict=True):
                col.metric(f"{MODEL_NAMES[c.split('_')[0]]}: top tag correct", f"{out[c].mean():.0%}")
            st.caption("If these rows were also used to train the models, these scores are higher than on "
                       "truly new questions. The honest test-set scores are in the **Models** tab.")

        chart_model = keys[-1]
        counts = out[f"{chart_model}_top_tag"].value_counts().head(15)
        st.markdown(f"**Most common top tags** ({MODEL_NAMES[chart_model]})")
        st.bar_chart(counts.rename("questions" if not is_paper else "papers"), horizontal=True,
                     height=max(160, 30 * len(counts)))

        f1, f2 = st.columns(2)
        query = f1.text_input("🔍 Search titles", key="batch_search")
        tag_filter = f2.multiselect("Filter by top tag", sorted(set(out[[f"{k}_top_tag" for k in keys]].stack())),
                                    key="batch_tag_filter")
        view = out
        if query:
            view = view[view["title"].str.contains(query, case=False, regex=False)]
        if tag_filter:
            view = view[view[[f"{k}_top_tag" for k in keys]].isin(tag_filter).any(axis=1)]
        st.caption(f"Showing {len(view)} of {len(out)} rows")
        st.dataframe(view, hide_index=True)

        buf = io.StringIO()
        out.to_csv(buf, index=False)
        st.download_button("Download all results (CSV)", buf.getvalue().encode("utf-8"),
                           file_name=f"tagged_{dataset}.csv", mime="text/csv", type="primary")

# ----- Models -----
with models_tab:
    scores = model_scores(dataset)
    if scores.empty:
        st.info("No test results found for this dataset.")
    else:
        st.markdown(f"**Test-set scores on {DATASETS[dataset]['title']}** (data the models never saw in training)")
        metric_cols = st.columns(len(scores.columns))
        for col, name in zip(metric_cols, scores.columns, strict=True):
            col.metric(f"{name} · top tag correct", f'{scores.loc["Top tag correct", name]:.1%}')
        st.bar_chart(scores, stack=False, height=320, y_label="score (higher is better)")
        st.dataframe(scores.style.format("{:.3f}"))
        st.caption("Top tag correct: the first suggestion is a real tag. True tags in top 3: share of real tags "
                   "found among the first three suggestions. F1 combines precision and recall (micro = overall, "
                   "macro = every tag counts equally). Exact match: the whole tag set is right.")
