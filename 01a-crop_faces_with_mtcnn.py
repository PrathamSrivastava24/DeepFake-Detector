import json
import os
import cv2
import tensorflow as tf
from mtcnn import MTCNN

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
print(tf.__version__)

physical_devices = tf.config.list_physical_devices("GPU")
print("GPUs:", physical_devices)
if physical_devices:
    for dev in physical_devices:
        tf.config.experimental.set_memory_growth(dev, True)

base_path = ".\\train_sample_videos\\"
metadata_file = os.path.join(base_path, "metadata.json")
if not os.path.isfile(metadata_file):
    raise SystemExit(
        f"Missing {metadata_file}. Place raw videos and metadata.json in '{base_path}' first."
    )


def get_filename_only(file_path):
    file_basename = os.path.basename(file_path)
    return os.path.splitext(file_basename)[0]


with open(metadata_file, encoding="utf-8") as metadata_json:
    metadata = json.load(metadata_json)
    print(len(metadata))

detector = MTCNN()

for filename in metadata.keys():
    tmp_path = os.path.join(base_path, get_filename_only(filename))
    if not os.path.isdir(tmp_path):
        print("Skipping missing directory:", tmp_path)
        continue
    print("Processing Directory: " + tmp_path)
    frame_images = [
        x for x in os.listdir(tmp_path) if os.path.isfile(os.path.join(tmp_path, x))
    ]
    faces_path = os.path.join(tmp_path, "faces")
    os.makedirs(faces_path, exist_ok=True)
    print("Cropping Faces from Images...")

    for frame in frame_images:
        img_path = os.path.join(tmp_path, frame)
        bgr = cv2.imread(img_path)
        if bgr is None:
            continue
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        results = detector.detect_faces(image)
        print("Face Detected:", len(results))
        count = 0

        for result in results:
            bounding_box = result["box"]
            confidence = result["confidence"]
            if len(results) < 2 or confidence > 0.95:
                margin_x = bounding_box[2] * 0.3
                margin_y = bounding_box[3] * 0.3
                x1 = max(0, int(bounding_box[0] - margin_x))
                x2 = min(image.shape[1], int(bounding_box[0] + bounding_box[2] + margin_x))
                y1 = max(0, int(bounding_box[1] - margin_y))
                y2 = min(image.shape[0], int(bounding_box[1] + bounding_box[3] + margin_y))
                crop_image = image[y1:y2, x1:x2]
                if crop_image.size == 0:
                    continue
                new_filename = "{}-{:02d}.png".format(
                    os.path.join(faces_path, get_filename_only(frame)), count
                )
                count += 1
                cv2.imwrite(new_filename, cv2.cvtColor(crop_image, cv2.COLOR_RGB2BGR))
            else:
                print("Skipped a face..")
