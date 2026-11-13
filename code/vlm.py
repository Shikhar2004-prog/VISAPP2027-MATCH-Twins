"""Unified wrapper around HF image-text-to-text VLMs.

VLM(name).generate(images, questions)          -> list[str]  (greedy, short answers)
VLM(name).logprob(images, questions, answers)  -> (sum_logp, n_tokens) per row
images may contain None (text-only / blind prompt).
"""
import math, torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MODELS = {
    # short name : (hf id, family)
    "smolvlm256m": ("HuggingFaceTB/SmolVLM-256M-Instruct", "smol"),
    "smolvlm500m": ("HuggingFaceTB/SmolVLM-500M-Instruct", "smol"),
    "smolvlm2b": ("HuggingFaceTB/SmolVLM2-2.2B-Instruct", "smol"),
    "qwen2vl2b": ("Qwen/Qwen2-VL-2B-Instruct", "qwen"),
    "internvl3_2b": ("OpenGVLab/InternVL3-2B-hf", "intern"),
    "qwen25vl3b": ("Qwen/Qwen2.5-VL-3B-Instruct", "qwen"),
    "qwen3vl4b": ("Qwen/Qwen3-VL-4B-Instruct", "qwen"),
    "qwen25vl7b": ("Qwen/Qwen2.5-VL-7B-Instruct", "qwen"),
    "llavaov7b": ("llava-hf/llava-onevision-qwen2-7b-ov-hf", "llava"),
    "internvl3_8b": ("OpenGVLab/InternVL3-8B-hf", "intern"),
    "qwen3vl8b": ("Qwen/Qwen3-VL-8B-Instruct", "qwen"),
}
SUFFIX = "\nAnswer the question using a single word or phrase."
MAX_SIDE = 448  # all images resized so the longer side is 448 px (fair, fast)


def prep_image(im):
    if im is None:
        return None
    im = im.convert("RGB")
    w, h = im.size
    s = MAX_SIDE / max(w, h)
    if s < 1:
        im = im.resize((max(28, round(w * s)), max(28, round(h * s))), Image.BICUBIC)
    return im


class VLM:
    def __init__(self, name, device="cuda:0", adapter=None, dtype=torch.bfloat16):
        hf, self.family = MODELS.get(name, (name, "qwen"))
        self.name = name
        kw = {}
        if self.family == "qwen":
            kw = dict(min_pixels=64 * 28 * 28, max_pixels=256 * 28 * 28)
        self.proc = AutoProcessor.from_pretrained(hf, **kw)
        if self.family == "intern" and hasattr(self.proc, "image_processor"):
            try:
                self.proc.image_processor.crop_to_patches = False
            except Exception:
                pass
        if self.family == "smol" and hasattr(self.proc, "image_processor"):
            try:
                self.proc.image_processor.do_image_splitting = False
            except Exception:
                pass
        self.tok = self.proc.tokenizer
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForImageTextToText.from_pretrained(
            hf, dtype=dtype, device_map={"": device}, attn_implementation="sdpa")
        if adapter is not None:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.device = device

    # ---------------------------------------------------------------- prompts
    def prompt(self, has_image, question):
        content = ([{"type": "image"}] if has_image else []) + [
            {"type": "text", "text": question + SUFFIX}]
        msgs = [{"role": "user", "content": content}]
        kw = {}
        if self.family == "qwen" and "Qwen3" in getattr(self.model.config, "_name_or_path", ""):
            kw = {}
        return self.proc.apply_chat_template(msgs, add_generation_prompt=True, **kw)

    def _batch(self, images, texts):
        ims = [prep_image(i) for i in images]
        has = [i is not None for i in ims]
        if all(has):
            if self.family in ("smol", "intern", "llava") :
                kw = {"crop_to_patches": False} if self.family == "intern" else {}  # one 448px tile (setting the attribute is ignored)
                enc = self.proc(text=texts, images=[[i] for i in ims] if self.family == "smol" else ims,
                                return_tensors="pt", padding=True, **kw)
            else:
                enc = self.proc(text=texts, images=ims, return_tensors="pt", padding=True)
        elif not any(has):
            enc = self.proc(text=texts, return_tensors="pt", padding=True)
        else:
            raise ValueError("mixed image/no-image batch")
        return enc.to(self.device)

    # ---------------------------------------------------------------- generate
    @torch.inference_mode()
    def generate(self, images, questions, max_new_tokens=10):
        texts = [self.prompt(i is not None, q) for i, q in zip(images, questions)]
        enc = self._batch(images, texts)
        out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  num_beams=1, pad_token_id=self.tok.pad_token_id)
        out = out[:, enc["input_ids"].shape[1]:]
        return [s.strip() for s in self.tok.batch_decode(out, skip_special_tokens=True)]

    # ---------------------------------------------------------------- scoring
    def _ans_len(self, prompt, ans):
        a = len(self.tok(prompt + ans, add_special_tokens=False).input_ids)
        b = len(self.tok(prompt, add_special_tokens=False).input_ids)
        return max(1, a - b)

    def build_tf(self, images, questions, answers):
        prompts = [self.prompt(i is not None, q) for i, q in zip(images, questions)]
        if self.family == "smol":  # SmolVLM template ends with "Assistant:" and answers start with a space
            answers = [" " + a for a in answers]
        full = [p + a for p, a in zip(prompts, answers)]
        nans = [self._ans_len(p, a) for p, a in zip(prompts, answers)]
        enc = self._batch(images, full)
        return enc, nans

    def tf_logits(self, enc, keep=0):
        if keep:
            try:
                return self.model(**enc, logits_to_keep=keep).logits
            except TypeError:
                pass
        return self.model(**enc).logits

    @staticmethod
    def answer_logp(logits, input_ids, nans):
        """sum log p of the last n tokens of each (left-padded) row.
        logits may cover only the last k positions (k >= max(n)+1)."""
        k = logits.shape[1]
        lp = torch.log_softmax(logits[:, :-1].float(), -1)
        tgt = input_ids[:, input_ids.shape[1] - k + 1:]
        tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # B x (T-1)
        out = []
        T = tok_lp.shape[1]
        for r, n in enumerate(nans):
            out.append(tok_lp[r, T - n:].sum())
        return torch.stack(out)

    @torch.inference_mode()
    def logprob(self, images, questions, answers):
        enc, nans = self.build_tf(images, questions, answers)
        logits = self.tf_logits(enc, keep=max(nans) + 1)
        return self.answer_logp(logits, enc["input_ids"], nans).cpu().tolist(), nans
