import os
import random
import shutil
import xml.etree.ElementTree as ET

RAW_IMAGES_DIR = r"raw_dataset/images"
RAW_ANN_DIR = r"raw_dataset/annotations"
OUTPUT_DIR = r"dataset"

CLASSES = ["without helmet", "with helmet"]

random.seed(42)

def make_dirs():
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(OUTPUT_DIR, "images", split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, "labels", split), exist_ok=True)

def convert_box(size, box):
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    xmin, xmax, ymin, ymax = box
    x = (xmin + xmax) / 2.0
    y = (ymin + ymax) / 2.0
    w = xmax - xmin
    h = ymax - ymin
    return x*dw, y*dh, w*dw, h*dh

def parse_xml(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)

    yolo_lines = []

    for obj in root.findall("object"):
        cls = obj.find("name").text.lower()

        if cls not in CLASSES:
            continue

        cls_id = CLASSES.index(cls)

        xmlbox = obj.find("bndbox")
        xmin = float(xmlbox.find("xmin").text)
        xmax = float(xmlbox.find("xmax").text)
        ymin = float(xmlbox.find("ymin").text)
        ymax = float(xmlbox.find("ymax").text)

        x, y, w, h = convert_box((width, height), (xmin, xmax, ymin, ymax))
        yolo_lines.append(f"{cls_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

    return yolo_lines

def main():
    make_dirs()

    xml_files = [f for f in os.listdir(RAW_ANN_DIR) if f.endswith(".xml")]

    random.shuffle(xml_files)

    train_split = int(0.7 * len(xml_files))
    val_split = int(0.85 * len(xml_files))

    splits = {
        "train": xml_files[:train_split],
        "val": xml_files[train_split:val_split],
        "test": xml_files[val_split:]
    }

    for split, files in splits.items():
        for xml_file in files:
            xml_path = os.path.join(RAW_ANN_DIR, xml_file)
            image_name = xml_file.replace(".xml", ".png")

            image_path = os.path.join(RAW_IMAGES_DIR, image_name)

            if not os.path.exists(image_path):
                image_path = image_path.replace(".png", ".jpg")

            if not os.path.exists(image_path):
                continue

            yolo_data = parse_xml(xml_path)

            new_image_path = os.path.join(OUTPUT_DIR, "images", split, os.path.basename(image_path))
            shutil.copy(image_path, new_image_path)

            label_path = os.path.join(OUTPUT_DIR, "labels", split, xml_file.replace(".xml", ".txt"))

            with open(label_path, "w") as f:
                f.write("\n".join(yolo_data))

    # create yaml
    with open(os.path.join(OUTPUT_DIR, "data.yaml"), "w") as f:
        f.write("""train: dataset/images/train
val: dataset/images/val
test: dataset/images/test

nc: 2
names: ['helmet', 'head']
""")

    print("Dataset prepared successfully!")

if __name__ == "__main__":
    main()