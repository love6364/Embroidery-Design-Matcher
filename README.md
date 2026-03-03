
# 🎨 Embroidery Design Matcher  
### AI-Powered Visual & Text-Based Design Retrieval using CLIP & FAISS

An intelligent embroidery design retrieval system that enables users to search visually similar embroidery patterns using either image uploads or natural language descriptions.

This project leverages **Fashion-CLIP (Vision + NLP)** and **FAISS similarity search** to provide fast and accurate multimodal search capabilities for large embroidery design collections.

---

## 🚀 Problem Statement

In the fashion and textile industry, designers often need to:

- Find similar embroidery patterns from large archives
- Maintain design consistency across collections
- Identify design inspirations
- Avoid duplicate pattern creation

Manual searching is time-consuming and inefficient.

This project solves this problem by building an AI-powered search engine that understands both:

- 📷 Visual features of embroidery images
- ✍️ Natural language descriptions

---

## 🧠 Solution Overview

The system uses:

- **Fashion-CLIP** for extracting image and text embeddings
- **FAISS** for efficient high-dimensional similarity search
- **Streamlit** for an interactive web interface
- **Incremental indexing system** using file hashing

It supports dual search modes:

- 🔍 Image-to-Image Search
- ✍️ Text-to-Image Search

---

## 🏗️ System Architecture

Frontend (Streamlit UI)  
⬇  
Embedding Generation (Fashion-CLIP)  
⬇  
Vector Indexing & Similarity Search (FAISS)  
⬇  
Top-K Matching Design Results  

---

## 🛠️ Tech Stack

- Python
- Streamlit
- PyTorch
- Transformers (Hugging Face)
- Fashion-CLIP
- FAISS (Facebook AI Similarity Search)
- NumPy
- Pillow

---


## 🔍 Core Features

### 1️⃣ Image Database Indexing
- Automatically scans folder for embroidery images
- Supports JPG, PNG, WEBP, JFIF formats
- MD5 hash-based change detection
- Incremental indexing (processes only new/modified images)

### 2️⃣ Image-Based Search
- Upload embroidery image
- Extract visual features using Fashion-CLIP
- Retrieve Top-10 visually similar designs

### 3️⃣ Text-Based Search
- Enter descriptive text (e.g., "floral red embroidery")
- Convert text into embedding
- Retrieve visually matching embroidery patterns

### 4️⃣ High Performance Search
- 512-dimensional embedding vectors
- Cosine similarity using FAISS IndexFlatIP
- Sub-second search response time
- GPU acceleration supported

---

## 📊 Performance

| Metric | Result |
|--------|--------|
| Indexing Speed | ~50-100 images/min |
| Search Speed | < 5 second |
| Embedding Size | 512 dimensions |
| Storage | ~2KB per image |
| Scalability | Supports 10,000+ images |

---

## 📸 Application Preview

### 🏠 Home Page
![Home](00.png)

### 🔄 Indexing Process
![Indexing](01.png)

### 🔍 Image Search
![Image Search](02.png)

### 🎯 Matching Results
![Results](03.png)

### ✍️ Text Search
![Text Search](08.png)


---
---


