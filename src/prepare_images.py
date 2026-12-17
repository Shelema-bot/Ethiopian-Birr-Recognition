
from pathlib import Path
from PIL import Image
from collections import Counter

SOURCE_DIR = Path("dataset/split")
OUTPUT_DIR = Path("dataset/ready")

CLASSES = ["10", "50", "100", "200"]
SPLITS = ["train", "validation", "test"]

IMG_SIZE = 224


def prepare_image(image_path):
    with Image.open(image_path) as img:
        image = img.convert("RGB")

    # Resize without stretching the banknote
    image.thumbnail((IMG_SIZE, IMG_SIZE))

    # Create a white square background
    canvas = Image.new(
        "RGB",
        (IMG_SIZE, IMG_SIZE),
        (255, 255, 255)
    )

    # Center the banknote
    x = (IMG_SIZE - image.width) // 2
    y = (IMG_SIZE - image.height) // 2

    canvas.paste(image, (x, y))

    return canvas


def main():
    counts = Counter()
    errors = 0

    for split in SPLITS:
        for denomination in CLASSES:

            input_folder = SOURCE_DIR / split / denomination
            output_folder = OUTPUT_DIR / split / denomination

            output_folder.mkdir(parents=True, exist_ok=True)

            for image_path in input_folder.glob("*.jpg"):
                try:
                    processed = prepare_image(image_path)

                    output_path = output_folder / image_path.name
                    processed.save(output_path, quality=95)

                    counts[split] += 1

                except Exception as error:
                    print("Error:", image_path, error)
                    errors += 1

    print("\n========== PREPROCESSING REPORT ==========")

    for split in SPLITS:
        print(f"{split}: {counts[split]} images")

    print("Total processed:", sum(counts.values()))
    print("Errors:", errors)
    print("Image dimensions:", IMG_SIZE, "x", IMG_SIZE)
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
