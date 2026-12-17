
import zipfile
import xml.etree.ElementTree as ET

from pathlib import Path
from collections import Counter
from io import BytesIO
from PIL import Image

# Project folders
DOWNLOADS = Path.home() / "Downloads"
PROJECT_DIR = Path.cwd()

XML_ZIP = DOWNLOADS / "CV.zip"
IMAGE_ZIP = DOWNLOADS / "cvobject.zip"

OUTPUT_DIR = PROJECT_DIR / "dataset" / "raw"

# Only the four denominations in our project
ALLOWED_LABELS = {"10", "50", "100", "200"}


def main():
    saved = Counter()
    skipped = Counter()

    print("Opening dataset archives...")

    with zipfile.ZipFile(XML_ZIP) as xml_archive, \
         zipfile.ZipFile(IMAGE_ZIP) as image_archive:

        # Find all image files
        image_files = {
            Path(name).name: name
            for name in image_archive.namelist()
            if name.lower().endswith((".jpg", ".jpeg", ".png"))
        }

        # Find all XML annotation files
        xml_files = [
            name for name in xml_archive.namelist()
            if name.lower().endswith(".xml")
        ]

        print("XML files:", len(xml_files))
        print("Images:", len(image_files))

        for xml_name in xml_files:
            try:
                root = ET.fromstring(xml_archive.read(xml_name))

                filename = root.findtext("filename")

                if not filename:
                    skipped["missing_filename"] += 1
                    continue

                image_name = Path(filename).name
                image_member = image_files.get(image_name)

                if image_member is None:
                    skipped["missing_image"] += 1
                    continue

                # Read the original image
                with Image.open(
                    BytesIO(image_archive.read(image_member))
                ) as original:
                    image = original.convert("RGB")

                # Process every annotated banknote
                objects = root.findall("object")

                for index, obj in enumerate(objects, start=1):
                    label = obj.findtext("name")

                    # Ignore denominations outside our project
                    if label not in ALLOWED_LABELS:
                        skipped[f"label_{label}"] += 1
                        continue

                    box = obj.find("bndbox")

                    if box is None:
                        skipped["missing_box"] += 1
                        continue

                    try:
                        xmin = int(box.findtext("xmin"))
                        ymin = int(box.findtext("ymin"))
                        xmax = int(box.findtext("xmax"))
                        ymax = int(box.findtext("ymax"))
                    except (TypeError, ValueError):
                        skipped["invalid_box"] += 1
                        continue

                    # Check bounding box coordinates
                    if (
                        xmin < 0 or ymin < 0
                        or xmax > image.width or ymax > image.height
                        or xmax <= xmin or ymax <= ymin
                    ):
                        skipped["invalid_box"] += 1
                        continue

                    # Crop the individual banknote
                    cropped = image.crop((xmin, ymin, xmax, ymax))

                    # Save into the correct denomination folder
                    output_folder = OUTPUT_DIR / label
                    output_folder.mkdir(parents=True, exist_ok=True)

                    output_name = (
                        f"{Path(image_name).stem}_object_{index}.jpg"
                    )

                    output_path = output_folder / output_name
                    cropped.save(output_path, quality=95)

                    saved[label] += 1

            except Exception as error:
                skipped["xml_or_image_error"] += 1
                print(f"Could not process {xml_name}: {error}")

    print("\n========== EXTRACTION REPORT ==========")

    for label in sorted(ALLOWED_LABELS, key=int):
        print(f"{label} Birr: {saved[label]} images")

    print("\nSkipped items:")
    for reason, count in sorted(skipped.items()):
        print(f"{reason}: {count}")

    print("\nTotal cropped images:", sum(saved.values()))
    print("Output folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
