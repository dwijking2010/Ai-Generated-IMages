import time
import requests
from PIL import Image, ImageEnhance, ImageFilter
from io import BytesIO
from config import HF_API_KEY

MODELS = [
    "ByteDance/SDXL-Lightning",
    "black-forest-labs/FLUX.1-dev",
    "stabilityai/stable-diffusion-xl-base-1.0",
]

HEADERS = {
    "Authorization": f"Bearer {HF_API_KEY}",
    "Accept": "image/png"
}


# ---------------- IMAGE GENERATION ----------------
def generate_image_from_text(prompt):
    payload = {"inputs": prompt}
    last_err = None

    for model in MODELS:
        url = f"https://router.huggingface.co/hf-inference/models/{model}"

        for _ in range(3):
            try:
                r = requests.post(url, headers=HEADERS, json=payload, timeout=120)
            except requests.exceptions.RequestException as e:
                last_err = str(e)
                continue

            ct = (r.headers.get("content-type") or "").lower()

            # Model loading → wait and retry
            if r.status_code == 503 and "application/json" in ct:
                try:
                    wait_s = int(r.json().get("estimated_time", 5))
                except Exception:
                    wait_s = 5
                time.sleep(wait_s + 1)
                continue

            # Success → image returned
            if r.status_code == 200 and "application/json" not in ct:
                try:
                    return Image.open(BytesIO(r.content)).convert("RGB")
                except Exception:
                    last_err = "Failed to load image bytes"
                    break

            # Error response
            try:
                body = r.json() if "application/json" in ct else r.text
            except Exception:
                body = r.text

            last_err = f"Failed with status code {r.status_code}: {body}"
            break

    raise Exception(last_err or "Request failed")


# ---------------- POST PROCESS ----------------
def post_process_image(image):
    image = ImageEnhance.Brightness(image).enhance(1.2)
    image = ImageEnhance.Contrast(image).enhance(1.3)
    return image.filter(ImageFilter.GaussianBlur(radius=2))


# ---------------- MAIN PROGRAM ----------------
def main():
    print("Welcome to the Post Processing Magic Workshop")
    print("Type 'exit' to quit")

    while True:
        user_input = input("Tell something to draw: ")

        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        try:
            print("Generating... please wait...")
            image = generate_image_from_text(user_input)

            print("Applying post-processing effects...")
            processed_image = post_process_image(image)
            processed_image.show()

            save_option = input("Save? (yes/no): ").strip().lower()

            if save_option == "yes":
                file_name = input("Enter image file name: ").strip()
                processed_image.save(f"{file_name}.png")
                print(f"Image saved as {file_name}.png\n")

            print("-" * 80 + "\n")

        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()