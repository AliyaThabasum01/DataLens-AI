
import streamlit as st
import pandas as pd
import plotly.express as px
import json
from google import genai

st.set_page_config(
    page_title="DataLens AI",
    page_icon="📊",
    layout="wide"
)

# ---------- DESIGN ----------
st.markdown("""
<style>
.stApp {
    background: #090d18;
    color: #f1f5f9;
}
[data-testid="stSidebar"] {
    background: #111827;
}
h1, h2, h3 {
    color: #ffffff;
}
div.stButton > button {
    background: #7657ff;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
}
div.stButton > button:hover {
    background: #927aff;
    color: white;
}
.metric-card {
    background: #151e30;
    border: 1px solid #29364e;
    padding: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ---------- HEADER ----------
st.title("📊 DataLens AI")
st.caption("Your data. Decoded by AI. Turn raw information into useful insights.")

# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown("## ⚙️ Workspace")
    api_key = st.text_input(
        "Gemini API Key",
        type="password",
        help="Enter your own Gemini API key."
    )
    st.markdown("---")
    st.markdown("### 📁 Upload Dataset")
    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"]
    )
    st.markdown("---")
    st.caption("DataLens AI | Intelligent Data Workspace")

# ---------- GEMINI ----------
def ask_gemini(prompt):
    if not api_key.strip():
        st.error("Please enter your Gemini API key in the sidebar.")
        return None

    try:
        client = genai.Client(api_key=api_key.strip())
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )
        return response.text
    except Exception as e:
        st.error(f"Gemini error: {e}")
        return None

# ---------- LOAD DATA ----------
if uploaded_file is None:
    st.markdown("## Welcome to your Data Workspace")
    st.write(
        "Upload a CSV dataset to explore patterns, "
        "visualize trends and discover insights with AI."
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("01", "Upload", "Import CSV data")
    col2.metric("02", "Explore", "Analyze patterns")
    col3.metric("03", "Discover", "Generate AI insights")

    st.info("👈 Upload a CSV file using the sidebar to get started.")

else:
    try:
        df = pd.read_csv(uploaded_file)

        if df.empty or len(df.columns) == 0:
            st.error("This CSV file is empty.")
            st.stop()

        st.success("Dataset uploaded successfully!")

        # ---------- OVERVIEW ----------
        st.markdown("## 📌 Dataset Overview")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Rows", f"{len(df):,}")
        c2.metric("Total Columns", len(df.columns))
        c3.metric("Missing Values", f"{int(df.isna().sum().sum()):,}")
        c4.metric("Duplicate Rows", f"{int(df.duplicated().sum()):,}")

        # ---------- TABS ----------
        overview, analysis, visualize, ai_lab = st.tabs([
            "📋 Data Explorer",
            "🔍 Data Detective",
            "📈 Visualizations",
            "🤖 AI Insights"
        ])

        # ---------- DATA EXPLORER ----------
        with overview:
            st.markdown("### Your Dataset")
            st.dataframe(df, use_container_width=True)

            st.markdown("### Column Information")
            info = pd.DataFrame({
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str).values,
                "Missing Values": df.isna().sum().values,
                "Unique Values": df.nunique().values
            })
            st.dataframe(info, use_container_width=True, hide_index=True)

            st.download_button(
                "⬇️ Download Dataset",
                df.to_csv(index=False),
                file_name="datalens_dataset.csv",
                mime="text/csv"
            )

        # ---------- DATA DETECTIVE ----------
        with analysis:
            st.markdown("### 🔍 Data Detective")
            st.write("Discover data quality issues in your dataset.")

            missing = df.isna().sum()
            duplicates = int(df.duplicated().sum())

            left, right = st.columns(2)

            with left:
                st.markdown("#### Missing Values")
                missing_df = pd.DataFrame({
                    "Column": missing.index,
                    "Missing": missing.values
                })
                missing_df = missing_df[missing_df["Missing"] > 0]

                if missing_df.empty:
                    st.success("No missing values detected!")
                else:
                    st.dataframe(
                        missing_df,
                        use_container_width=True,
                        hide_index=True
                    )

            with right:
                st.markdown("#### Duplicate Records")
                if duplicates == 0:
                    st.success("No duplicate rows detected!")
                else:
                    st.warning(f"{duplicates} duplicate rows found.")

            st.markdown("#### Statistical Summary")
            st.dataframe(
                df.describe(include="all").T,
                use_container_width=True
            )

            if st.button("🧹 Remove Duplicate Rows"):
                cleaned = df.drop_duplicates()
                st.session_state["cleaned_data"] = cleaned
                st.success(
                    f"Removed {len(df) - len(cleaned)} duplicate rows."
                )

            if "cleaned_data" in st.session_state:
                st.download_button(
                    "⬇️ Download Cleaned CSV",
                    st.session_state["cleaned_data"].to_csv(index=False),
                    file_name="cleaned_dataset.csv",
                    mime="text/csv"
                )

        # ---------- VISUALIZATIONS ----------
        with visualize:
            st.markdown("### 📈 Data Visualization")
            st.write("Create charts from your dataset.")

            numeric_cols = df.select_dtypes(
                include="number"
            ).columns.tolist()

            categorical_cols = df.select_dtypes(
                exclude="number"
            ).columns.tolist()

            if not numeric_cols:
                st.warning("No numeric columns available for charts.")
            else:
                chart_type = st.selectbox(
                    "Choose chart type",
                    ["Bar Chart", "Line Chart", "Scatter Plot", "Histogram"]
                )

                x_options = (
                    categorical_cols + numeric_cols
                    if chart_type != "Histogram"
                    else numeric_cols
                )

                x_col = st.selectbox("Select X-axis", x_options)

                if chart_type != "Histogram":
                    y_col = st.selectbox(
                        "Select Y-axis",
                        numeric_cols
                    )

                if st.button("Generate Chart"):
                    if chart_type == "Bar Chart":
                        fig = px.bar(df, x=x_col, y=y_col)
                    elif chart_type == "Line Chart":
                        fig = px.line(df, x=x_col, y=y_col)
                    elif chart_type == "Scatter Plot":
                        fig = px.scatter(df, x=x_col, y=y_col)
                    else:
                        fig = px.histogram(df, x=x_col)

                    fig.update_layout(
                        template="plotly_dark",
                        paper_bgcolor="#090d18",
                        plot_bgcolor="#111827"
                    )
                    st.plotly_chart(fig, use_container_width=True)

        # ---------- AI INSIGHTS ----------
        with ai_lab:
            st.markdown("### 🤖 AI Data Analyst")
            st.write(
                "Ask questions about your dataset "
                "and receive AI-generated explanations."
            )

            question = st.text_area(
                "Ask your data anything",
                placeholder=(
                    "Example: What are the most interesting "
                    "patterns in this dataset?"
                ),
                height=100
            )

            if st.button("✨ Analyze My Data"):
                if not question.strip():
                    st.warning("Enter a question first.")
                else:
                    with st.spinner("AI is analyzing your dataset..."):
                        sample = df.head(30).to_string(index=False)
                        summary = df.describe(
                            include="all"
                        ).to_string()

                        prompt = f"""
You are an expert data analyst.

Analyze the following dataset information.

Dataset shape: {df.shape}
Column names: {list(df.columns)}
Data types: {df.dtypes.astype(str).to_dict()}
Missing values: {df.isna().sum().to_dict()}

Statistical summary:
{summary}

First 30 rows:
{sample}

User question:
{question}

Instructions:
- Give a clear and useful answer.
- Explain patterns in simple language.
- Use actual values from the provided information.
- Do not invent statistics or claim to have inspected
  rows that were not provided.
- Mention when the available sample is insufficient.
"""
                        result = ask_gemini(prompt)

                    if result:
                        st.markdown("### 💡 AI Analysis")
                        st.markdown(result)

                        st.download_button(
                            "⬇️ Download AI Report",
                            result,
                            file_name="datalens_ai_report.txt"
                        )

    except Exception as e:
        st.error(f"Unable to read this CSV file: {e}")

# ---------- FOOTER ----------
st.markdown("---")
st.caption("DataLens AI • Explore Data. Discover Meaning.")
