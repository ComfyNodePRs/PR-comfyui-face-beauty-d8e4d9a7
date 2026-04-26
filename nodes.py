import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter


SIZE_MIN = 1024
SIZE_MAX = 2048


class FaceCropData:
    def __init__(self, crops_info, orig_size):
        self.crops_info = crops_info  # list of dicts, one per face
        self.orig_size  = orig_size   # (W, H) of original image


class FaceCropSquareNode:
    """
    Crops each detected face as a square, clamps to [1024, 2048], outputs as list.
    Red box = original detection, Green box = expanded square crop region.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image":    ("IMAGE",),
                "segs":     ("SEGS",),
                "dilation": ("INT", {"default": 32, "min": 0, "max": 512,
                                     "step": 4, "display": "slider"}),
            }
        }

    RETURN_TYPES     = ("IMAGE", "IMAGE",  "FACE_CROP_DATA")
    RETURN_NAMES     = ("preview", "face_crops", "crop_data")
    OUTPUT_IS_LIST   = (False,    True,    False)
    FUNCTION         = "crop_faces"
    CATEGORY         = "FaceBeauty"

    def crop_faces(self, image, segs, dilation):
        img_np   = (image[0].cpu().numpy() * 255).astype(np.uint8)
        img_pil  = Image.fromarray(img_np).convert("RGB")
        H, W     = img_np.shape[:2]
        seg_list = segs[1]

        if not seg_list:
            dummy = torch.zeros(1, SIZE_MIN, SIZE_MIN, 3)
            return ([image], [dummy], FaceCropData([], (W, H)))

        preview_pil = img_pil.copy()
        draw        = ImageDraw.Draw(preview_pil)
        crops_info  = []
        face_tensors = []

        for seg in seg_list:
            x1, y1, x2, y2 = seg.bbox

            # expand to square + dilation
            cx   = (x1 + x2) / 2
            cy   = (y1 + y2) / 2
            half = max(x2 - x1, y2 - y1) / 2 + dilation

            sx1    = int(max(0, cx - half))
            sy1    = int(max(0, cy - half))
            sx2    = int(min(W,  cx + half))
            sy2    = int(min(H,  cy + half))
            crop_w = sx2 - sx1
            crop_h = sy2 - sy1

            # draw: red = detection, green = crop area
            draw.rectangle([x1, y1, x2, y2],    outline=(255, 0,   0), width=2)
            draw.rectangle([sx1, sy1, sx2, sy2], outline=(0,   255, 0), width=3)

            # crop and pad to perfect square (handles edge-clamped images)
            face_crop   = img_pil.crop((sx1, sy1, sx2, sy2))
            max_side    = max(crop_w, crop_h)
            face_square = Image.new("RGB", (max_side, max_side), (0, 0, 0))
            pad_x       = (max_side - crop_w) // 2
            pad_y       = (max_side - crop_h) // 2
            face_square.paste(face_crop, (pad_x, pad_y))

            # clamp size to [SIZE_MIN, SIZE_MAX]
            send_size = max(SIZE_MIN, min(SIZE_MAX, max_side))
            if send_size != max_side:
                face_send = face_square.resize((send_size, send_size), Image.LANCZOS)
            else:
                face_send = face_square

            t = torch.from_numpy(
                np.array(face_send).astype(np.float32) / 255.0
            ).unsqueeze(0)
            face_tensors.append(t)

            crops_info.append({
                "sx1": sx1, "sy1": sy1, "sx2": sx2, "sy2": sy2,
                "crop_w": crop_w, "crop_h": crop_h,
                "max_side": max_side,
                "pad_x": pad_x, "pad_y": pad_y,
                "send_size": send_size,
            })

        preview_tensor = torch.from_numpy(
            np.array(preview_pil).astype(np.float32) / 255.0
        ).unsqueeze(0)

        return ([preview_tensor], face_tensors, FaceCropData(crops_info, (W, H)))


class FacePasteBackNode:
    """
    Pastes processed face crops back onto the original image with feathered edges.
    Accepts a list of processed faces (one per detected face).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original_image":  ("IMAGE",),
                "processed_faces": ("IMAGE",),
                "crop_data":       ("FACE_CROP_DATA",),
                "feather":         ("INT", {"default": 16, "min": 0, "max": 128,
                                            "step": 2, "display": "slider"}),
            }
        }

    RETURN_TYPES  = ("IMAGE",)
    RETURN_NAMES  = ("image",)
    INPUT_IS_LIST = True
    OUTPUT_IS_LIST = (False,)
    FUNCTION      = "paste_back"
    CATEGORY      = "FaceBeauty"

    def _make_feather_mask(self, crop_w, crop_h, feather):
        inner_w = max(1, crop_w - feather * 2)
        inner_h = max(1, crop_h - feather * 2)
        inner   = Image.new("L", (inner_w, inner_h), 255)
        mask    = Image.new("L", (crop_w, crop_h), 0)
        mask.paste(inner, (feather, feather))
        if feather > 0:
            mask = mask.filter(ImageFilter.GaussianBlur(radius=feather * 0.6))
        return mask

    def paste_back(self, original_image, processed_faces, crop_data, feather):
        # unwrap list inputs
        orig_img   = original_image[0]
        crop_data  = crop_data[0]
        feather    = feather[0]

        orig_np    = (orig_img[0].cpu().numpy() * 255).astype(np.uint8)
        result_pil = Image.fromarray(orig_np).convert("RGB")

        if not crop_data.crops_info:
            return ([orig_img],)

        for i, info in enumerate(crop_data.crops_info):
            if i >= len(processed_faces):
                break

            face_tensor = processed_faces[i]
            face_np     = (face_tensor[0].cpu().numpy() * 255).astype(np.uint8)
            face_pil    = Image.fromarray(face_np).convert("RGB")

            sx1      = info["sx1"]
            sy1      = info["sy1"]
            crop_w   = info["crop_w"]
            crop_h   = info["crop_h"]
            max_side = info["max_side"]
            pad_x    = info["pad_x"]
            pad_y    = info["pad_y"]

            # model output should be send_size × send_size; resize back to max_side
            if face_pil.size[0] != max_side:
                face_pil = face_pil.resize((max_side, max_side), Image.LANCZOS)

            # remove padding to recover the actual crop region
            face_unpadded = face_pil.crop((pad_x, pad_y, pad_x + crop_w, pad_y + crop_h))

            mask = self._make_feather_mask(crop_w, crop_h, feather)
            result_pil.paste(face_unpadded, (sx1, sy1), mask)

        result_tensor = torch.from_numpy(
            np.array(result_pil).astype(np.float32) / 255.0
        ).unsqueeze(0)
        return ([result_tensor],)


NODE_CLASS_MAPPINGS = {
    "FaceCropSquare": FaceCropSquareNode,
    "FacePasteBack":  FacePasteBackNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FaceCropSquare": "Face Crop Square",
    "FacePasteBack":  "Face Paste Back",
}
