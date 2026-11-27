"""portable JSONL의 image 경로를 PIL image로 바꾸는 최소 SFT loader입니다."""
import json
from pathlib import Path

from PIL import Image


def load_records(root, split="train", inference=False):
    root = Path(root).resolve()
    if split not in {"train", "validation"}:
        raise ValueError("train 또는 validation만 허용합니다")
    suffix = ".inference" if inference else ""
    for line in (root / f"{split}{suffix}.jsonl").read_text().splitlines():
        row = json.loads(line)
        images = []
        for relative in row["images"]:
            path = (root / relative).resolve()
            if not path.is_relative_to(root):
                raise ValueError("bundle 밖의 image 경로입니다")
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        image_slots = sum(c["type"] == "image" for m in row["messages"] for c in m["content"])
        if len(images) != 2 or image_slots != len(images):
            raise ValueError("image 수와 placeholder 수가 다릅니다")
        # ID·정답 metadata는 model 입력에 전달하지 않습니다.
        yield {"images": images, "messages": row["messages"]}
