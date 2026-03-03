import os
from transformers import CLIPProcessor, CLIPModel

SAVE_PATH = "fashion_clip_local"

def download_model():
    if os.path.exists(SAVE_PATH) and len(os.listdir(SAVE_PATH)) > 0:
        print("✅ Fashion-CLIP already downloaded")
        return

    os.makedirs(SAVE_PATH, exist_ok=True)

    print("🔄 Downloading Fashion-CLIP from Hugging Face...")
    model = CLIPModel.from_pretrained("patrickjohncyh/fashion-clip")
    processor = CLIPProcessor.from_pretrained("patrickjohncyh/fashion-clip")

    print("💾 Saving model locally...")
    model.save_pretrained(SAVE_PATH)
    processor.save_pretrained(SAVE_PATH)

    print("✅ Model download & save completed")


if __name__ == "__main__":
    download_model()
