from comfy import nodes
from comfy.sd import load_lora_for_models

class MultiLoRABooster:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
            },
            "optional": {
                "lora1_path": ("STRING", {"default": "lora1.safetensors"}),
                "lora1_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "lora2_path": ("STRING", {"default": "lora2.safetensors"}),
                "lora2_strength": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 2.0, "step": 0.05}),
                "lora3_path": ("STRING", {"default": ""}),
                "lora3_strength": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "lora4_path": ("STRING", {"default": ""}),
                "lora4_strength": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0, "step": 0.05}),
                "lora5_path": ("STRING", {"default": ""}),
                "lora5_strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 2.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("MODEL", "CLIP")
    RETURN_NAMES = ("model", "clip")
    FUNCTION = "apply_multi_lora"
    CATEGORY = "custom/multi_lora"

    def apply_multi_lora(self, model, clip, **kwargs):
        current_model = model
        current_clip = clip

        for i in range(1, 6):  # 5 LoRA для прикладу, можна розширити до 10
            path_key = f"lora{i}_path"
            strength_key = f"lora{i}_strength"

            lora_path = kwargs.get(path_key, "")
            strength = kwargs.get(strength_key, 0.0)

            if lora_path and strength > 0:
                try:
                    current_model, current_clip = load_lora_for_models(
                        current_model, current_clip, lora_path, strength, strength
                    )
                except Exception as e:
                    print(f"Error loading LoRA {i}: {e}")

        return (current_model, current_clip)

NODE_CLASS_MAPPINGS = {
    "MultiLoRABooster": MultiLoRABooster
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MultiLoRABooster": "Multi LoRA Booster (5 slots)"
}