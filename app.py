
import os
import json
import pickle
import hashlib
from PIL import Image
import numpy as np
import streamlit as st
import torch
from transformers import CLIPModel, CLIPProcessor
import faiss

# ---------------- CONFIG ----------------
MODEL_NAME = "patrickjohncyh/fashion-clip"
MODEL_DIR = "fashion_clip_local"
INDEX_FILE = "faiss.index"
META_FILE = "metadata.pkl"
HASH_FILE = "image_hash.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VALID_EXT = (".jpg", ".jpeg", ".png", ".webp", ".jfif")

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .sub-header {
        color: #666;
        font-size: 0.9rem;
        margin-bottom: 1.5rem;
    }
    .card {
        background: white;
        border-radius: 10px;
        padding: 1rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
        border-left: 4px solid #667eea;
    }
    .match-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 0.5rem;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s;
    }
    .match-card:hover {
        transform: translateY(-2px);
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.4rem 1rem;
        border-radius: 6px;
        font-weight: bold;
        width: 100%;
    }
    .info-box {
        background: #e8f4fd;
        border-left: 4px solid #2196F3;
        padding: 0.6rem;
        border-radius: 0 6px 6px 0;
        margin: 0.5rem 0;
    }
    .success-box {
        background: #e8f7ef;
        border-left: 4px solid #4CAF50;
        padding: 0.6rem;
        border-radius: 0 6px 6px 0;
        margin: 0.5rem 0;
    }
    .query-image-container {
        max-width: 75px;
        margin: 0 auto;
    }
    .small-text {
        font-size: 0.8rem;
        color: #666;
        margin: 0;
    }
    .compact-spacing {
        margin: 0;
        padding: 0;
    }
</style>
""", unsafe_allow_html=True)

# ---------------- STREAMLIT SETUP ----------------
st.set_page_config(page_title="Embroidery Design Matcher", layout="wide", page_icon="🎨")

# Header - No white lines
st.markdown('<h1 class="main-header compact-spacing">🎨 Embroidery Design Matcher</h1>', unsafe_allow_html=True)


# ---------------- MODEL ----------------
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_DIR):
        with st.spinner("📥 Downloading Fashion-CLIP model..."):
            model = CLIPModel.from_pretrained(MODEL_NAME)
            processor = CLIPProcessor.from_pretrained(MODEL_NAME)
            model.save_pretrained(MODEL_DIR)
            processor.save_pretrained(MODEL_DIR)

    model = CLIPModel.from_pretrained(MODEL_DIR).to(DEVICE).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_DIR)
    return model, processor

model, processor = load_model()

# ---------------- HELPERS ----------------
def img_hash(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def load_hashes():
    return json.load(open(HASH_FILE)) if os.path.exists(HASH_FILE) else {}

def save_hashes(h):
    json.dump(h, open(HASH_FILE, "w"), indent=2)

def safe_normalize(x):
    if hasattr(x, "pooler_output"):
        x = x.pooler_output
    elif hasattr(x, "last_hidden_state"):
        x = x.last_hidden_state.mean(dim=1)
    return x / torch.norm(x, dim=-1, keepdim=True)

def image_embedding(img):
    inputs = processor(images=img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        emb = model.get_image_features(**inputs)
    emb = safe_normalize(emb)
    return emb.cpu().numpy()

def text_embedding(text):
    inputs = processor(text=[text], return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        emb = model.get_text_features(**inputs)
    emb = safe_normalize(emb)
    return emb.cpu().numpy()

def get_image_name(path):
    base = os.path.basename(path)
    name, _ = os.path.splitext(base)
    return name

# ---------------- INDEXING ----------------
def build_index(folder):
    old_hashes = load_hashes()
    new_hashes = {}

    embeddings = []
    paths = []

    img_files = [
        os.path.join(r, f)
        for r, _, files in os.walk(folder)
        for f in files
        if f.lower().endswith(VALID_EXT)
    ]

    if not img_files:
        st.error("❌ No valid images found")
        return

    progress_bar = st.progress(0)
    status_text = st.empty()
    
    st.markdown('<div class="info-box compact-spacing">', unsafe_allow_html=True)
    st.write(f"🔍 Found {len(img_files)} images to process")
    st.markdown('</div>', unsafe_allow_html=True)

    new_count = 0
    for i, path in enumerate(img_files):
        try:
            h = img_hash(path)
            new_hashes[path] = h

            if old_hashes.get(path) == h:
                continue

            img = Image.open(path).convert("RGB")
            emb = image_embedding(img)

            embeddings.append(emb[0])
            paths.append(path)
            new_count += 1

            status_text.text(f"🔄 Indexing: {os.path.basename(path)[:30]}")
            progress_bar.progress((i + 1) / len(img_files))

        except Exception as e:
            st.warning(f"⚠️ Skipped {os.path.basename(path)}")

    if new_count == 0 and os.path.exists(INDEX_FILE):
        st.markdown('<div class="success-box compact-spacing">', unsafe_allow_html=True)
        st.success("✅ Index already up to date")
        st.markdown('</div>', unsafe_allow_html=True)
        return

    if not embeddings and os.path.exists(INDEX_FILE):
        save_hashes(new_hashes)
        st.info("ℹ️ No new images to add")
        return

    embeddings = np.array(embeddings).astype("float32")

    if os.path.exists(INDEX_FILE):
        old_index = faiss.read_index(INDEX_FILE)
        old_paths = pickle.load(open(META_FILE, "rb"))
        old_index.add(embeddings)
        paths = old_paths + paths
        index = old_index
    else:
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

    faiss.write_index(index, INDEX_FILE)
    pickle.dump(paths, open(META_FILE, "wb"))
    save_hashes(new_hashes)

    st.markdown('<div class="success-box compact-spacing">', unsafe_allow_html=True)
    st.success(f"✅ Indexing Complete: {len(paths)} images")
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- SEARCH ----------------
def search(query_emb, top_k=10):
    index = faiss.read_index(INDEX_FILE)
    paths = pickle.load(open(META_FILE, "rb"))
    scores, idx = index.search(query_emb.astype("float32"), top_k)
    results = []
    for j, i in enumerate(idx[0]):
        if i < len(paths):
            results.append((paths[i], float(scores[0][j])))
    return results

# ---------------- MAIN UI ----------------
st.markdown('<div class="card compact-spacing">', unsafe_allow_html=True)
st.subheader("📁 Image Database Setup")

folder = st.text_input(
    "Enter the path to your embroidery design folder:",
    placeholder="Example: C:/EmbroideryDesigns or /home/user/designs",
    help="This folder will be scanned for images (jpg, png, webp, jpeg, jfif)"
)

if folder and os.path.exists(folder):
    total = sum(
        f.lower().endswith(VALID_EXT)
        for _, _, files in os.walk(folder)
        for f in files
    )
    st.markdown(f'<div class="info-box compact-spacing">📸 Found <b>{total}</b> images</div>', unsafe_allow_html=True)
elif folder:
    st.warning("⚠️ Folder not found")

col1, col2 = st.columns(2)
with col1:
    if st.button("⚡ Build/Update Index", use_container_width=True):
        if not folder or not os.path.exists(folder):
            st.error("Please enter a valid folder path")
        else:
            with st.spinner("Building index..."):
                build_index(folder)

with col2:
    if st.button("🔄 Check Index Status", use_container_width=True):
        if os.path.exists(INDEX_FILE):
            paths = pickle.load(open(META_FILE, "rb")) if os.path.exists(META_FILE) else []
            st.success(f"✅ Index ready: {len(paths)} images")
        else:
            st.warning("No index found")
st.markdown('</div>', unsafe_allow_html=True)

# Search Section
st.markdown('<div class="card compact-spacing">', unsafe_allow_html=True)
st.subheader("🔍 Search Embroidery Designs")

search_col1, search_col2 = st.columns(2)

with search_col1:
    st.markdown("#### 📤 Image Search")
    img_file = st.file_uploader(
        "Upload an embroidery design:",
        type=list(VALID_EXT),
        label_visibility="collapsed"
    )
    if img_file:
        # Very small query image container
        st.markdown('<div class="query-image-container" style="max-width: 120px; margin: 5px auto;">', unsafe_allow_html=True)
        st.image(img_file, width=300)
        st.markdown('</div>', unsafe_allow_html=True)

with search_col2:
    st.markdown("#### ✍️ Text Search")
    text_query = st.text_input(
        "Describe the design:",
        placeholder="e.g., floral embroidery, geometric pattern, traditional motif",
        label_visibility="collapsed"
    )
    example_texts = ["floral embroidery", "geometric pattern", "traditional motif", "modern design"]
    st.markdown(f'<p class="small-text compact-spacing">Try: {" • ".join(example_texts)}</p>', unsafe_allow_html=True)

search_button = st.button("🔍 Find Similar Designs", type="primary", use_container_width=True)

if search_button:
    if not os.path.exists(INDEX_FILE):
        st.error("❌ No index found. Build index first.")
        st.stop()

    if img_file:
        with st.spinner("Processing image..."):
            img = Image.open(img_file).convert("RGB")
            q_emb = image_embedding(img)
            search_type = "Image"
    elif text_query:
        with st.spinner("Processing text query..."):
            q_emb = text_embedding(text_query)
            search_type = "Text"
    else:
        st.warning("⚠️ Upload image OR enter text query")
        st.stop()

    with st.spinner("Searching for similar designs..."):
        results = search(q_emb, top_k=10)

    if results:
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Results Header - No white lines
        st.markdown('<h3 class="compact-spacing">🎯 Top 10 Matching Designs</h3>', unsafe_allow_html=True)
        
        # Display in grid (5x2 for top 10)
        cols = st.columns(5)
        for idx, (path, _) in enumerate(results):
            if idx < 10:  # Ensure only top 10
                with cols[idx % 5]:
                    try:
                        st.markdown('<div class="match-card compact-spacing">', unsafe_allow_html=True)
                        img = Image.open(path)
                        st.image(img, use_container_width=True)
                        img_name = get_image_name(path)
                        st.markdown(f"<p class='small-text compact-spacing'><b>{img_name}</b></p>", unsafe_allow_html=True)
                        st.markdown('</div>', unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"Error loading image")
    else:
        st.warning("No results found")

# Footer - Compact
st.markdown("""
<div style="text-align: center; color: #666; padding: 0.2rem; margin-top: 1rem;">
    <p class="small-text compact-spacing">Embroidery Design Matcher • Powered by Fashion-CLIP & FAISS</p>
</div>
""", unsafe_allow_html=True)
