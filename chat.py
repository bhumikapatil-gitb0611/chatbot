import pandas as pd
import gradio as gr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- Load CSV Data ---
try:
    df = pd.read_csv("updated_data.csv")
    df.fillna("", inplace=True)
    corpus = df["scheme_name"].astype(str) + " " + df["details"].astype(str) + " " + df["benefits"].astype(str)
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(corpus)
    data_loaded = True
except FileNotFoundError:
    print("Error: updated_data.csv not found.")
    data_loaded = False

# --- Helper to format text ---
def format_text_as_list(text):
    if not text:
        return "* No information provided."
    items = [item.strip() for item in text.replace(';', '\n').split('\n') if item.strip()]
    return "<ul>" + "".join([f"<li>{item}</li>" for item in items]) + "</ul>"

# --- Get all related schemes ---
def get_top_schemes(query):
    if not data_loaded:
        return []
    vec = vectorizer.transform([query])
    similarity = cosine_similarity(vec, X).flatten()
    
    # Get all indices where similarity > 0
    related_indices = [i for i, sim in enumerate(similarity) if sim > 0]
    
    # Sort indices by similarity descending
    related_indices.sort(key=lambda i: similarity[i], reverse=True)
    
    top_schemes = []
    for idx in related_indices:
        scheme = df.iloc[idx]
        top_schemes.append({
            "name": scheme.get('scheme_name', 'Unknown Scheme'),
            "Eligibility": format_text_as_list(scheme.get('eligibility', '')),
            "Benefits": format_text_as_list(scheme.get('benefits', '')),
            "Details": format_text_as_list(scheme.get('details', '')),
            "Application": format_text_as_list(scheme.get('application', '')),
            "Documents": format_text_as_list(scheme.get('documents', ''))
        })
    return top_schemes

# --- Generate HTML for boxes ---
def generate_boxes_html(schemes):
    html = ""
    for i, scheme in enumerate(schemes):
        html += f"<h2>{scheme['name']}</h2>"
        html += f"""
        <div class="box-container">
            <div class="box" id="box{i}_1">{scheme['Eligibility']}</div>
            <div class="box" id="box{i}_2">{scheme['Benefits']}</div>
            <div class="box" id="box{i}_3">{scheme['Details']}</div>
            <div class="box" id="box{i}_4">{scheme['Application']}</div>
            <div class="box" id="box{i}_5">{scheme['Documents']}</div>
        </div>
        """
    html += """
    <script>
    document.querySelectorAll('.box-container').forEach(container => {
        const boxes = container.querySelectorAll('.box');
        boxes.forEach(box => {
            box.addEventListener('click', () => {
                boxes.forEach(b => b.classList.remove('active'));
                box.classList.add('active');
            });
        });
    });
    </script>
    """
    return html

# --- Gradio UI ---
with gr.Blocks(css="""
    html, body, .gradio-container {
        background-color: #000000 !important;
        color: #ffffff !important;
        font-family: 'Inter', sans-serif;
    }
    .gradio-container {
        border: 2px solid #8a2be2;
        box-shadow: 0 0 25px 8px rgba(138, 43, 226, 0.4);
        border-radius: 16px;
        padding: 20px;
        margin: 20px;
    }
    h1, h2 {
        text-align: center;
        color: #b57cff;
        text-shadow: 0 0 15px rgba(180, 100, 255, 0.8);
    }
    ul li {
        color: #f1e6ff;
        margin-bottom: 6px;
    }
    .box-container {
        display: flex;
        gap: 10px;
        margin-bottom: 20px;
        justify-content: center;
    }
    .box {
        flex: 1;
        height: 220px;
        background: #1a1a1a;
        border: 1px solid #b57cff55;
        border-radius: 12px;
        padding: 15px;
        overflow: auto;
        cursor: pointer;
        color: #f2f2f2;
        transition: all 0.3s ease;
        box-shadow: 0 0 15px rgba(181, 124, 255, 0.2);
    }
    .box:hover {
        box-shadow: 0 0 25px rgba(181, 124, 255, 0.5);
        transform: scale(1.02);
    }
    .box.active {
        flex: 2;
        background: linear-gradient(135deg, #b57cff, #9f7bff);
        color: #000000;
        box-shadow: 0 0 30px rgba(181, 124, 255, 0.8);
    }
    .gr-textbox {
        border: 1.5px solid #8a2be2 !important;
        border-radius: 10px !important;
        box-shadow: 0 0 20px rgba(138, 43, 226, 0.4);
    }
    .gr-textbox textarea {
        background: #141416 !important;
        color: #ffffff !important;
        border: none !important;
    }
    .gr-textbox textarea:focus {
        outline: none !important;
        box-shadow: 0 0 30px rgba(181, 124, 255, 0.8) !important;
    }
    .gr-textbox label {
        color: #b57cff !important;
        font-weight: bold;
    }
    .box::-webkit-scrollbar {
        width: 6px;
    }
    .box::-webkit-scrollbar-thumb {
        background: #b57cff;
        border-radius: 10px;
    }
    .box::-webkit-scrollbar-track {
        background: #1a1a1a;
    }
""") as demo:

    gr.Markdown("<h1>💬 SS SchemeStream Chatbot</h1>")
    query_input = gr.Textbox(label="Ask about any scheme", placeholder="E.g., schemes for farmers in Uttar Pradesh...")
    boxes_html = gr.HTML("Results will appear here.")

    def update(query):
        schemes = get_top_schemes(query)
        if not schemes:
            return "<p style='color:red;'>No data available.</p>"
        return generate_boxes_html(schemes)

    query_input.submit(update, inputs=query_input, outputs=boxes_html)
    query_input.change(update, inputs=query_input, outputs=boxes_html)

demo.launch(server_port=7860)
