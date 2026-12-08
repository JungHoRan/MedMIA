import os
import warnings
import shutil
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig, BitsAndBytesConfig
import torch
from llava.model import *
from llava.constants import DEFAULT_IMAGE_PATCH_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN

def create_offline_clip_processor():
    """Create a CLIP image processor without downloading configuration."""
    from transformers import CLIPImageProcessor
    
    # Standard CLIP ViT-L/14 configuration.
    processor_config = {
        "crop_size": {"height": 224, "width": 224},
        "do_center_crop": True,
        "do_convert_rgb": True,
        "do_normalize": True,
        "do_rescale": True,
        "do_resize": True,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_processor_type": "CLIPImageProcessor",
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "resample": 3,  # PIL.Image.BICUBIC
        "rescale_factor": 0.00392156862745098,
        "size": {"shortest_edge": 224}
    }
    
    # Construct the processor directly from the local configuration.
    return CLIPImageProcessor(**processor_config)

def load_pretrained_model(model_path, model_base, model_name, load_8bit=False, load_4bit=False, device_map="auto", device="cuda", use_flash_attn=False, **kwargs):
    """Load a model with offline vision-tower fallback support."""
    kwargs = {"device_map": device_map, **kwargs}

    if device != "cuda":
        kwargs['device_map'] = {"": device}

    if load_8bit:
        kwargs['load_in_8bit'] = True
    elif load_4bit:
        kwargs['load_in_4bit'] = True
        kwargs['quantization_config'] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
    else:
        kwargs['torch_dtype'] = torch.float16

    if use_flash_attn:
        kwargs['attn_implementation'] = 'flash_attention_2'

    if "llava" in model_name.lower():
        # Load the tokenizer.
        if model_base is not None:
            tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)

        # Load the model configuration.
        cfg_pretrained = AutoConfig.from_pretrained(model_path)
        
        print(f"Loading model: {model_name}")
        print(f"Configured vision tower: {getattr(cfg_pretrained, 'mm_vision_tower', 'None')}")
        
        # Load the complete model.
        if 'mpt' in model_name.lower():
            model = LlavaMptForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)
        elif 'mistral' in model_name.lower():
            model = LlavaMistralForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)
        else:
            model = LlavaLlamaForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs)
        
        print("Base model loaded; preparing the vision tower...")
        
        # Retrieve the vision tower.
        vision_tower = model.get_vision_tower()
        
        if vision_tower is not None:
            print(f"Found integrated vision tower: {type(vision_tower)}")
            # Load the vision tower if needed.
            if hasattr(vision_tower, 'is_loaded'):
                if not vision_tower.is_loaded:
                    print("Loading vision tower...")
                    try:
                        vision_tower.load_model()
                        print("Vision tower loaded.")
                    except Exception as e:
                        print(f"Failed to load vision tower: {e}")
                else:
                    print("Vision tower is already loaded.")
            else:
                print("Vision tower has no is_loaded attribute; assuming it is ready.")
        else:
            print("No preloaded vision tower found; attempting initialization...")
            
            # Obtain the configured vision-tower name.
            vision_tower_name = getattr(cfg_pretrained, 'mm_vision_tower', None)
            if vision_tower_name is None:
                # Fall back to the default vision tower.
                vision_tower_name = 'openai/clip-vit-large-patch14'
                print(f"Vision tower is not configured; using default: {vision_tower_name}")
            else:
                print(f"Vision tower from configuration: {vision_tower_name}")
            
            # Build the vision tower.
            try:
                vision_tower = build_vision_tower(cfg_pretrained, delay_load=True)
                if vision_tower is not None:
                    # Initialize the vision modules.
                    if hasattr(model, 'get_model') and hasattr(model.get_model(), 'initialize_vision_modules'):
                        model.get_model().initialize_vision_modules(
                            model_args=cfg_pretrained,
                            fsdp=None
                        )
                    
                    # Load the vision-tower weights.
                    if hasattr(vision_tower, 'load_model'):
                        vision_tower.load_model()
                        print("Vision tower built and loaded.")
                else:
                    print("Failed to build the vision tower.")
            except Exception as e:
                print(f"Error while building vision tower: {e}")
                print("Continuing with the integrated vision components...")

        # Initialize the image processor with an offline fallback.
        print("Creating image processor...")
        try:
            # First try to load a local processor configuration.
            from transformers import CLIPImageProcessor
            try:
                image_processor = CLIPImageProcessor.from_pretrained(model_path, local_files_only=True)
                print("Loaded image processor from the model path.")
            except:
                print("No image-processor configuration found; creating one offline.")
                image_processor = create_offline_clip_processor()
                print("Created image processor offline.")
        except Exception as e:
            print(f"Failed to create image processor: {e}")
            # Final fallback: implement the minimal processor locally.
            class SimpleImageProcessor:
                def __init__(self):
                    self.size = {"shortest_edge": 224}
                    self.crop_size = {"height": 224, "width": 224}
                    self.image_mean = [0.48145466, 0.4578275, 0.40821073]
                    self.image_std = [0.26862954, 0.26130258, 0.27577711]
                
                def preprocess(self, images, return_tensors="pt"):
                    # Apply the minimal image preprocessing pipeline.
                    import torchvision.transforms as transforms
                    from PIL import Image
                    
                    if not isinstance(images, list):
                        images = [images]
                    
                    transform = transforms.Compose([
                        transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                        transforms.CenterCrop(224),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=self.image_mean, std=self.image_std)
                    ])
                    
                    processed = []
                    for img in images:
                        if isinstance(img, str):
                            img = Image.open(img).convert('RGB')
                        processed.append(transform(img))
                    
                    return {"pixel_values": torch.stack(processed)}
            
            image_processor = SimpleImageProcessor()
            print("Using the simple image processor.")

        # Add multimodal special tokens.
        if hasattr(cfg_pretrained, 'mm_use_im_start_end') and cfg_pretrained.mm_use_im_start_end:
            tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
            model.resize_token_embeddings(len(tokenizer))

        if hasattr(cfg_pretrained, 'mm_use_im_patch_token') and cfg_pretrained.mm_use_im_patch_token:
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
            model.resize_token_embeddings(len(tokenizer))

        # Determine the context length.
        if hasattr(cfg_pretrained, 'max_sequence_length'):
            context_len = cfg_pretrained.max_sequence_length
        elif hasattr(cfg_pretrained, 'max_position_embeddings'):
            context_len = cfg_pretrained.max_position_embeddings
        else:
            context_len = 2048

    else:
        # Non-LLaVA model.
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        model = AutoModelForCausalLM.from_pretrained(model_path, low_cpu_mem_usage=True, **kwargs)
        image_processor = None
        context_len = 2048

    model.eval()
    print("Model loaded and set to evaluation mode.")
    return tokenizer, model, image_processor, context_len


def build_vision_tower(vision_tower_cfg, **kwargs):
    """Build the configured vision tower with safe fallbacks."""
    # Retrieve the vision-tower configuration safely.
    vision_tower = getattr(vision_tower_cfg, 'mm_vision_tower', None)
    if vision_tower is None:
        vision_tower = getattr(vision_tower_cfg, 'vision_tower', None)
    
    # Use a default tower when no configuration is available.
    if vision_tower is None:
        print("Warning: vision tower not configured; using the default CLIP model.")
        vision_tower = "openai/clip-vit-large-patch14"
    
    print(f"Building vision tower: {vision_tower}")
    
    # Check for a local model path when a tower is specified.
    is_absolute_path_exists = False
    if vision_tower is not None:
        try:
            is_absolute_path_exists = os.path.exists(vision_tower)
        except (TypeError, OSError):
            is_absolute_path_exists = False
    
    # Build the vision tower.
    if is_absolute_path_exists or (vision_tower and (
        vision_tower.startswith("openai") or 
        vision_tower.startswith("laion") or 
        "ShareGPT4V" in vision_tower or
        "clip" in vision_tower.lower()
    )):
        try:
            from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower
            return CLIPVisionTower(vision_tower, args=vision_tower_cfg, **kwargs)
        except Exception as e:
            print(f"Failed to build CLIPVisionTower: {e}")
            return None
    else:
        print(f"Unsupported vision-tower type: {vision_tower}")
        return None


def get_model_name_from_path(model_path):
    """Derive the model name from its path."""
    model_path = model_path.strip("/")
    model_paths = model_path.split("/")
    if model_paths[-1].startswith('checkpoint-'):
        return model_paths[-2] + "_" + model_paths[-1]
    else:
        return model_paths[-1]
