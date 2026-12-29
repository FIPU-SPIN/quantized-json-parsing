"""Save a bitsandbytes LLM.int8() checkpoint (vLLM's plugin only loads 8-bit from a saved checkpoint)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import environment  # noqa: F401
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer, BitsAndBytesConfig

src, out = sys.argv[1:3]
multimodal = hasattr(AutoConfig.from_pretrained(src), "vision_config")
cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
skip = ["lm_head", "visual", "vision_tower", "vision_model", "embed_vision", "embedding_projection", "embed_audio", "audio_tower", "multi_modal_projector"]
m = cls.from_pretrained(src, dtype=torch.bfloat16, device_map={"": 0},
                        quantization_config=BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip))
m.save_pretrained(out)
(AutoProcessor if multimodal else AutoTokenizer).from_pretrained(src).save_pretrained(out)
AutoTokenizer.from_pretrained(src).save_pretrained(out)
print(f"RESULT {src} quantize bnb-int8: {sum(f.stat().st_size for f in Path(out).glob('*.safetensors')) / 1e9:.2f} GB")
