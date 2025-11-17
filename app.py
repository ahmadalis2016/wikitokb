import streamlit as st
import requests
from bs4 import BeautifulSoup
import textstat
import json
import io
import pandas as pd
from openai import OpenAI
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter
import google.generativeai as genai

# -----------------------------
# Initialize clients
# -----------------------------
openai_client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])
genai.configure(api_key=st.secrets.get("GOOGLE_API_KEY", ""))

# -----------------------------
# Extract text from URL
# -----------------------------
def extract_text_from_url(url):
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
            tag.decompose()
        text = " ".join(soup.stripped_strings)
        return text[:10000]
    except Exception as e:
        return f"Error extracting content: {e}"

# -----------------------------
# Generate structured KB article
# -----------------------------
def generate_kb_article(text, url, kb_number="KB-IT-000001", model_choice="ChatGPT (GPT-4o-mini)"):
    prompt = f"""
You are an Enterprise Knowledge Base (KB) Editor.
Convert the following support article into a highly readable, well-structured, and standardized Knowledge Base article suitable for IT users. 
Follow this exact output format:
1. KB ID

Use the provided KB identifier: {kb_number}

2. Title

Provide a short, clear, descriptive title.

3. Keywords

List 5–10 relevant keywords that improve searchability (SEO).

4. Purpose

Write a 1–2 sentence explanation describing the purpose of this KB article.

5. Step-by-Step Instructions

Provide numbered, actionable, and technically accurate steps that help the user resolve the issue or complete the task.

6. Additional Notes

Include optional clarifications, cautions, tips, or references.

7. Language Requirement

Write in plain, factual English suitable for a Grade-8 reading level.
Avoid unnecessary jargon. Ensure clarity and accuracy.

Source URL

Include the source URL exactly as:
{url}

Content to Convert

Use the text below as the input material for generating the KB article:

{text[:5000]}
"""
    if model_choice == "ChatGPT (GPT-4o-mini)":
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        kb_article = response.choices[0].message.content.strip()
    else:
        model = genai.GenerativeModel("gemini-2.0-flash")
        response = model.generate_content(prompt)
        kb_article = response.text.strip()

    return kb_article

# -----------------------------
# Ensure readability and rewrite if low
# -----------------------------
def ensure_readability(kb_text, source_url, model_choice, min_score=60):
    score = textstat.flesch_reading_ease(kb_text)
    if score < min_score:
        st.warning(f"🟠 Readability ({round(score,2)}) is low — rewriting for clarity...")
        improve_prompt = f"""
        Rewrite the following Knowledge Base article to make it more readable (grade 8 level or better).
        Keep all factual content the same, just simplify and improve clarity.

        ARTICLE:
        {kb_text}
        """
        if model_choice == "ChatGPT (GPT-4o-mini)":
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": improve_prompt}],
                temperature=0.4,
            )
            kb_text = response.choices[0].message.content.strip()
        else:
            model = genai.GenerativeModel("gemini-2.0-flash")
            response = model.generate_content(improve_prompt)
            kb_text = response.text.strip()

        score = textstat.flesch_reading_ease(kb_text)
        st.success(f"✅ Rewritten for better readability (score: {round(score,2)})")

    return kb_text, round(score, 2)

# -----------------------------
# Export PDF
# -----------------------------
def export_to_pdf(kb_articles):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    elements = []

    for article in kb_articles:
        elements.append(Paragraph(f"<b>Source URL:</b> {article['url']}", styles["Normal"]))
        elements.append(Spacer(1, 10))
        elements.append(Paragraph(article["kb_article"].replace("\n", "<br/>"), styles["Normal"]))
        elements.append(Spacer(1, 20))
        elements.append(Paragraph(f"<b>Readability Score:</b> {article['readability']}", styles["Normal"]))
        elements.append(Spacer(1, 30))

    doc.build(elements)
    buffer.seek(0)
    return buffer

# -----------------------------
# Streamlit App UI
# -----------------------------
st.set_page_config(page_title="Wiki2Knowledge Pro", layout="wide")
st.title("📘 Wiki2Knowledge Pro: AI KB Article Generator")

st.markdown("""
Convert enterprise or public support articles into **structured, clear, and searchable Knowledge Base (KB) documents**.  
Supports both **ChatGPT (GPT-4o-mini)** and **Gemini-2.0-flash**, and auto-rewrites for better readability.
""")

# Model choice
model_choice = st.radio(
    "🤖 Choose AI Model:",
    ["ChatGPT (GPT-4o-mini)", "Gemini-2.0-flash"],
    horizontal=True
)

# URL input
urls_input = st.text_area(
    "🔗 Enter one or more URLs (one per line):",
    placeholder="https://support.google.com/accounts/answer/27441\nhttps://learn.microsoft.com/en-us/...",
    height=150
)

if st.button("🚀 Generate KB Articles"):
    urls = [u.strip() for u in urls_input.splitlines() if u.strip()]
    kb_articles = []

    if not urls:
        st.warning("⚠️ Please enter at least one valid URL.")
    else:
        progress = st.progress(0)
        total = len(urls)

        for i, url in enumerate(urls):
            kb_id = f"KB-IT-{i+1:06d}"
            st.write(f"🔍 Processing: {url}")

            raw = extract_text_from_url(url)
            kb_article = generate_kb_article(raw, url, kb_id, model_choice)
            kb_article, readability = ensure_readability(kb_article, url, model_choice)

            kb_articles.append({
                "url": url,
                "kb_article": kb_article,
                "readability": readability
            })
            progress.progress((i + 1) / total)

        st.success("✅ All KB articles generated successfully!")

        for item in kb_articles:
            with st.expander(f"📄 {item['url']}"):
                st.markdown(item["kb_article"])
                st.markdown(f"**🧮 Readability Score:** {item['readability']}")

        # Download options
        df = pd.DataFrame(kb_articles)
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("📄 Download CSV", csv, "kb_articles.csv", "text/csv")

        pdf_buffer = export_to_pdf(kb_articles)
        st.download_button("📘 Download PDF", pdf_buffer, "kb_articles.pdf", "application/pdf")

        st.download_button(
            "💾 Download JSON",
            data=json.dumps(kb_articles, indent=2),
            file_name="knowledge_base.json",
            mime="application/json"
        )
