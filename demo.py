"""Synthetic crack post-processing demo. All lengths are in pixels."""

import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np

from linking import apply, features
from measure import measure, skeleton


def example():
    # The grayscale image retains evidence inside the gap.
    truth = np.zeros((182, 340), np.uint8)
    path = np.array(
        [
            (22, 133),
            (54, 105),
            (78, 111),
            (124, 82),
            (213, 82),
            (247, 61),
            (263, 69),
            (314, 31),
        ],
        np.int32,
    )
    cv.polylines(truth, [path], False, 1, 3)
    cv.line(truth, (78, 111), (110, 153), 1, 1)
    image = np.where(truth, 42, 214).astype(np.uint8)
    mask = cv.dilate(truth, np.ones((3, 3), np.uint8))
    mask[:, 156:177] = 0
    return image, mask, truth


def refine(image, mask):
    """Trim weak boundary pixels without breaking existing components."""
    kernel = np.ones((3, 3), np.uint8)
    interior = cv.erode(mask, kernel)
    core = skeleton(np.pad(mask, 1))[1:-1, 1:-1]
    dark = cv.subtract(cv.blur(image, (11, 11)), image) >= 12
    proposal = mask & (interior | core | dark)
    count, labels = cv.connectedComponents(mask)
    for idx in range(1, count):
        region = labels == idx
        if cv.connectedComponents(proposal * region)[0] != 2:
            proposal[region] = 1
    return proposal


def process(image, mask):
    trimmed = refine(image, mask)
    _, result, edges = apply(
        features(trimmed, image), area=1, gap=32, cos=0.55, contrast=10
    )
    return trimmed, result, len(edges)


def preview(mask, trimmed, result):
    panels = []
    for title, layer in zip(("Input", "Trimmed", "Linked"), (mask, trimmed, result)):
        panel = np.full((230, 340, 3), (43, 34, 25), np.uint8)
        view = panel[42:224]
        view[layer > 0] = (231, 224, 200)
        if title == "Trimmed":
            view[mask > trimmed] = (92, 112, 249)
        if title == "Linked":
            view[result > trimmed] = (152, 220, 65)
        count = cv.connectedComponents(layer)[0] - 1
        cv.putText(
            panel,
            f"{title}  /  components: {count}",
            (14, 28),
            cv.FONT_HERSHEY_SIMPLEX,
            0.57,
            (245, 245, 245),
            1,
            cv.LINE_AA,
        )
        panels.append(panel)
    return np.hstack(panels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("output"))
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    image, mask, truth = example()
    trimmed, result, links = process(image, mask)
    panels = preview(mask, trimmed, result)
    for name, data in [("preview", panels), ("mask", result * 255)]:
        (out / (name + ".png")).write_bytes(cv.imencode(".png", data)[1].tobytes())
    _, rows = measure(result)
    with (out / "measurements.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for stage, layer in zip(("input", "trimmed", "linked"), (mask, trimmed, result)):
        iou = np.sum(layer & truth) / np.sum(layer | truth)
        print(
            f"{stage:8s} IoU={iou:.4f}  components={cv.connectedComponents(layer)[0] - 1}"
        )
    print(f"links={links}  measurements={out / 'measurements.csv'}")


if __name__ == "__main__":
    main()
