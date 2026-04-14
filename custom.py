import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import sys
import json
import numpy as np
import skimage.draw
import skimage.io
import matplotlib.pyplot as plt
import pandas as pd
from io import StringIO
from imgaug import augmenters as iaa

# Root directory
ROOT_DIR = "/home/roboticslab/Mask_RCNN-master/Mask_RCNN-master/"
sys.path.append(ROOT_DIR)

from mrcnn.config import Config
from mrcnn import model as modellib, utils as mrcnn_utils

COCO_WEIGHTS_PATH = os.path.join(ROOT_DIR, "mask_rcnn_coco.h5")
DEFAULT_LOGS_DIR = os.path.join(ROOT_DIR, "logs")


############################################################
# CONFIG
############################################################

class CustomConfig(Config):

    NAME = "object"

    IMAGES_PER_GPU = 1

    NUM_CLASSES = 1 + 5

    STEPS_PER_EPOCH = 100

    DETECTION_MIN_CONFIDENCE = 0.5

    IMAGE_MIN_DIM = 800
    IMAGE_MAX_DIM = 1024
    RPN_ANCHOR_SCALES = (16, 32, 64, 128, 256)


############################################################
# DATA AUGMENTATION
############################################################

augmentation = iaa.SomeOf((1,3), [
    iaa.Fliplr(0.5),
    iaa.Flipud(0.5),
    iaa.Multiply((0.8,1.2)),
    iaa.GammaContrast((0.8,1.2)),
    iaa.Affine(
        rotate=(-20,20),
        scale=(0.9,1.1)
    )
])


############################################################
# DATASET
############################################################

class CustomDataset(mrcnn_utils.Dataset):

    def load_custom(self, dataset_dir, subset):

        self.add_class("object", 1, "scissor")
        self.add_class("object", 2, "stapler")
        self.add_class("object", 3, "calculator")
        self.add_class("object", 4, "cube")
        self.add_class("object", 5, "mouse")

        dataset_subset_dir = os.path.join(dataset_dir, subset)

        annotation_json = os.path.join(
            dataset_dir,
            subset,
            f"{subset}_json.json"
        )

        with open(annotation_json) as f:
            annotations1 = json.load(f)

        annotations = list(annotations1.values())
        annotations = [a for a in annotations if a['regions']]

        name_dict = {
            "scissor": 1,
            "stapler": 2,
            "calculator": 3,
            "cube": 4,
            "mouse": 5
        }

        for a in annotations:

            polygons = []
            num_ids = []

            for region in a['regions']:

                polygons.append(region['shape_attributes'])

                attr = region['region_attributes']
                obj = attr.get("names") or attr.get("name")

                if obj in name_dict:
                    num_ids.append(name_dict[obj])

            if len(polygons) != len(num_ids):
                continue

            image_path = os.path.join(dataset_subset_dir, a['filename'])

            if not os.path.exists(image_path):
                continue

            image = skimage.io.imread(image_path)
            height, width = image.shape[:2]

            self.add_image(
                "object",
                image_id=a['filename'],
                path=image_path,
                width=width,
                height=height,
                polygons=polygons,
                num_ids=num_ids
            )


    def load_mask(self, image_id):

        info = self.image_info[image_id]

        mask = np.zeros(
            [info["height"], info["width"], len(info["polygons"])],
            dtype=np.uint8
        )

        for i, p in enumerate(info["polygons"]):

            rr, cc = skimage.draw.polygon(
                p['all_points_y'],
                p['all_points_x']
            )

            mask[rr, cc, i] = 1

        num_ids = np.array(info['num_ids'], dtype=np.int32)

        return mask, num_ids


############################################################
# METRICS
############################################################

def evaluate_map(model, dataset, config):

    APs = []

    for image_id in dataset.image_ids:

        image, image_meta, gt_class_id, gt_bbox, gt_mask = \
            modellib.load_image_gt(dataset, config, image_id)

        results = model.detect([image], verbose=0)
        r = results[0]

        AP, _, _, _ = mrcnn_utils.compute_ap(
            gt_bbox,
            gt_class_id,
            gt_mask,
            r["rois"],
            r["class_ids"],
            r["scores"],
            r['masks']
        )

        APs.append(AP)

    return np.mean(APs)


def evaluate_segmentation_metrics(model, dataset, config):

    total_intersection = 0
    total_union = 0
    total_correct = 0
    total_pixels = 0

    for image_id in dataset.image_ids:

        image, image_meta, gt_class_id, gt_bbox, gt_mask = \
            modellib.load_image_gt(dataset, config, image_id)

        results = model.detect([image], verbose=0)
        r = results[0]

        gt_semantic = np.zeros((gt_mask.shape[0], gt_mask.shape[1]), dtype=np.int32)

        for i in range(gt_mask.shape[-1]):
            gt_semantic[gt_mask[:,:,i]==1] = gt_class_id[i]

        pred_semantic = np.zeros_like(gt_semantic)

        for i in range(len(r["class_ids"])):
            pred_semantic[r["masks"][:,:,i]==1] = r["class_ids"][i]

        total_correct += np.sum(gt_semantic == pred_semantic)
        total_pixels += gt_semantic.size

        intersection = np.logical_and(gt_semantic>0, pred_semantic>0).sum()
        union = np.logical_or(gt_semantic>0, pred_semantic>0).sum()

        total_intersection += intersection
        total_union += union

    pixel_accuracy = total_correct / total_pixels
    mean_iou = total_intersection / total_union if total_union != 0 else 0

    return pixel_accuracy, mean_iou


############################################################
# TRAINING
############################################################

def train(model, config):

    dataset_train = CustomDataset()
    dataset_train.load_custom(os.path.join(ROOT_DIR, "Dataset"), "train")
    dataset_train.prepare()

    dataset_val = CustomDataset()
    dataset_val.load_custom(os.path.join(ROOT_DIR, "Dataset"), "val")
    dataset_val.prepare()

    print("Training images:", len(dataset_train.image_ids))
    print("Validation images:", len(dataset_val.image_ids))


    ############################################################
    # STAGE 1
    ############################################################

    model.train(dataset_train, dataset_val,
                learning_rate=config.LEARNING_RATE,
                epochs=30,
                layers='heads',
                augmentation=augmentation)

    history_stage1 = model.keras_model.history.history  # snapshot after Stage 1


    ############################################################
    # STAGE 2
    ############################################################

    model.train(dataset_train, dataset_val,
                learning_rate=config.LEARNING_RATE/10,
                epochs=60,
                layers='4+',
                augmentation=augmentation)

    history_stage2 = model.keras_model.history.history  # snapshot after Stage 2


    ############################################################
    # STAGE 3
    ############################################################

    model.train(dataset_train, dataset_val,
                learning_rate=config.LEARNING_RATE/100,
                epochs=90,
                layers='all',
                augmentation=augmentation)

    history_stage3 = model.keras_model.history.history  # snapshot after Stage 3


    ############################################################
    # LOSS PLOTS
    ############################################################

    # Concatenate loss across all 3 stages → full 90-epoch curve
    loss = (history_stage1.get("loss", []) +
            history_stage2.get("loss", []) +
            history_stage3.get("loss", []))

    val_loss = (history_stage1.get("val_loss", []) +
                history_stage2.get("val_loss", []) +
                history_stage3.get("val_loss", []))

    epochs_range = range(1, len(loss) + 1)

    # Stage boundary epoch numbers
    stage_boundaries = [30, 60]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)

    ax.plot(epochs_range, loss,
            color="#2166AC", linewidth=1.8, label="Training Loss")
    ax.plot(epochs_range, val_loss,
            color="#D6604D", linewidth=1.8, linestyle="--", label="Validation Loss")

    # Vertical stage dividers
    for i, xb in enumerate(stage_boundaries):
        ax.axvline(x=xb, color="#555555", linewidth=0.9,
                   linestyle=":", alpha=0.7)
        ax.text(xb + 0.6, ax.get_ylim()[1] * 0.97,
                f"Stage {i+2}", fontsize=7.5, color="#555555",
                verticalalignment="top")

    ax.text(1.6, ax.get_ylim()[1] * 0.97,
            "Stage 1", fontsize=7.5, color="#555555",
            verticalalignment="top")

    ax.set_xlabel("Epoch", fontsize=12, labelpad=6)
    ax.set_ylabel("Loss", fontsize=12, labelpad=6)
    ax.set_title("Training vs. Validation Loss over 90 Epochs",
                 fontsize=13, fontweight="bold", pad=10)

    ax.set_xlim(1, len(loss))
    ax.set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 80, 90])

    ax.legend(fontsize=10, frameon=True, framealpha=0.9,
              edgecolor="#cccccc", loc="upper right")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="both", labelsize=10, direction="in",
                   length=4, width=0.8)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.5, color="#aaaaaa")

    plt.tight_layout()
    plt.savefig("training_validation_loss.png", dpi=300, bbox_inches="tight")
    plt.close()


    ############################################################
    # LEARNING RATE PLOT
    ############################################################

    lr_list = []
    lr_list += [config.LEARNING_RATE]*30
    lr_list += [config.LEARNING_RATE/10]*30
    lr_list += [config.LEARNING_RATE/100]*30

    epochs_lr = range(1,len(lr_list)+1)

    plt.figure()
    plt.plot(epochs_lr, lr_list)
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate vs Epoch")
    plt.savefig("learning_rate_plot.png")
    plt.close()


    ############################################################
    # EVALUATION
    ############################################################

    inference_config = CustomConfig()

    inference_model = modellib.MaskRCNN(
        mode="inference",
        config=inference_config,
        model_dir=DEFAULT_LOGS_DIR
    )

    last_model = model.find_last()

    inference_model.load_weights(last_model, by_name=True)

    map_value = evaluate_map(inference_model, dataset_val, inference_config)

    pixel_accuracy, mean_iou = evaluate_segmentation_metrics(
        inference_model,
        dataset_val,
        inference_config
    )

    print("Final mAP:", map_value)
    print("Pixel Accuracy:", pixel_accuracy)
    print("Mean IoU:", mean_iou)


    ############################################################
    # SAVE RESULTS
    ############################################################

    results_df = pd.DataFrame({
        "mAP":[map_value],
        "Pixel_Accuracy":[pixel_accuracy],
        "Mean_IoU":[mean_iou]
    })

    results_df.to_csv("training_results.csv", index=False)


############################################################
# MAIN
############################################################

if __name__ == "__main__":

    config = CustomConfig()

    model = modellib.MaskRCNN(
        mode="training",
        config=config,
        model_dir=DEFAULT_LOGS_DIR
    )

    if not os.path.exists(COCO_WEIGHTS_PATH):
        mrcnn_utils.download_trained_weights(COCO_WEIGHTS_PATH)

    model.load_weights(
        COCO_WEIGHTS_PATH,
        by_name=True,
        exclude=[
            "mrcnn_class_logits",
            "mrcnn_bbox_fc",
            "mrcnn_bbox",
            "mrcnn_mask"
        ]
    )

    train(model, config)
