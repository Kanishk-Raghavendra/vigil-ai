"""A real on-device vision-language model (SmolVLM) used as the system under test.

The VLM does two things on a camera frame:
  * caption(frame)        -> a free-text description (its object mentions become claims)
  * probe(frame, objects) -> P(yes) for "Is there a <object> in the image?" (POPE-style probes)

Nothing here is simulated: weights come from the Hugging Face cache, and if they are missing
the constructor raises.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

MODELS = {
    "smolvlm-256m": "HuggingFaceTB/SmolVLM-256M-Instruct",
    "smolvlm-500m": "HuggingFaceTB/SmolVLM-500M-Instruct",
}
CAPTION_PROMPT = "Describe this traffic camera image in one sentence. Mention the objects you can see."
PROBE_PROMPT = "Is there a {obj} in the image? Answer yes or no."


@dataclass
class Caption:
    text: str
    ms: float


def _to_pil(frame_bgr: np.ndarray):
    from PIL import Image

    return Image.fromarray(np.ascontiguousarray(frame_bgr[..., ::-1]))


class EdgeVLM:
    def __init__(self, name: str = "smolvlm-500m", device: Optional[str] = None, threads: Optional[int] = None,
                 int8: bool = False, tiles: bool = False, max_side: int = 512):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from ..detector import pick_device

        self.name = name
        self.model_id = MODELS.get(name, name)
        self.device = pick_device(device)
        if threads:
            torch.set_num_threads(int(threads))
        # tiles=False: one 512-px view (64 image tokens). Tiling gives ~10x the tokens and is too slow for the edge.
        self.processor = AutoProcessor.from_pretrained(self.model_id, do_image_splitting=tiles,
                                                       size={"longest_edge": max_side})
        self.processor.tokenizer.padding_side = "left"
        dtype = torch.float16 if self.device in ("mps", "cuda") else torch.float32
        model = AutoModelForImageTextToText.from_pretrained(self.model_id, dtype=dtype)
        if int8:
            if self.device != "cpu":
                raise ValueError("int8 dynamic quantisation is CPU-only")
            engines = torch.backends.quantized.supported_engines
            torch.backends.quantized.engine = "qnnpack" if "qnnpack" in engines else engines[-1]  # Arm boards use qnnpack
            model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        self.model = model.to(self.device).eval()
        self.int8 = int8
        self.threads = threads
        tok = self.processor.tokenizer
        self._yes = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes", "yes", " yes")})
        self._no = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No", "no", " no")})
        self.last_ms: Dict[str, float] = {}

    # ------------------------------------------------------------------ helpers
    def _inputs(self, frame_bgr: np.ndarray, questions: Sequence[str]):
        pil = _to_pil(frame_bgr)
        prompts = [self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], add_generation_prompt=True)
            for q in questions]
        inp = self.processor(text=prompts, images=[[pil]] * len(prompts), return_tensors="pt", padding=True)
        return inp.to(self.device)

    def param_bytes(self) -> int:
        return int(sum(p.numel() * p.element_size() for p in self.model.parameters())
                   + sum(b.numel() * b.element_size() for b in self.model.buffers()))

    # ------------------------------------------------------------------ API
    def caption(self, frame_bgr: np.ndarray, prompt: str = CAPTION_PROMPT, max_new_tokens: int = 48) -> Caption:
        import torch

        inp = self._inputs(frame_bgr, [prompt])
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        ms = (time.perf_counter() - t0) * 1000
        self.last_ms["caption"] = ms
        text = self.processor.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return Caption(text=" ".join(text.split()), ms=ms)

    def probe(self, frame_bgr: np.ndarray, objects: Sequence[str], batch: int = 6) -> Dict[str, float]:
        """P(yes) for each object, normalised over the yes/no tokens of the first answer token."""
        import torch

        out: Dict[str, float] = {}
        t0 = time.perf_counter()
        objs = list(objects)
        for k in range(0, len(objs), batch):
            chunk = objs[k:k + batch]
            inp = self._inputs(frame_bgr, [PROBE_PROMPT.format(obj=o) for o in chunk])
            with torch.no_grad():
                logits = self.model(**inp).logits[:, -1].float()
            p = torch.softmax(logits, dim=-1)
            py = p[:, self._yes].sum(-1)
            pn = p[:, self._no].sum(-1)
            for o, a, b in zip(chunk, py.tolist(), pn.tolist()):
                out[o] = a / (a + b + 1e-9)
        self.last_ms["probe"] = (time.perf_counter() - t0) * 1000
        return out
