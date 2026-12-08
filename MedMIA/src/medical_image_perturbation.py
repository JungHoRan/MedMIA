import os
import torch
import sys
import re
import numpy as np
from PIL import Image, ImageEnhance
from pathlib import Path
from tqdm import tqdm
import json
import random
import traceback
from typing import Dict, List, Any, Optional, Union, Tuple

# Set CUDA device early (if needed, otherwise remove or manage via gpu_id)
# os.environ['CUDA_VISIBLE_DEVICES'] = '0' # Removed privacy-sensitive environment setting

# New imports for image perturbations and MedSAM2
from torchvision import transforms 
import scipy.ndimage # For Gaussian blur

# MedSAM2 imports
from medsam2.build_sam import build_sam2
from medsam2.sam2_image_predictor import SAM2ImagePredictor as MedSAM2ImagePredictor

# LLaVA-Med specific imports
from llava.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
    IMAGE_PLACEHOLDER,
)
from llava.conversation import conv_templates
from llava.utils import disable_torch_init
from llava.mm_utils import (
    process_images,
    tokenizer_image_token,
    get_model_name_from_path,
)

# LLaVA-Med model architecture
from llava.model import LlavaMistralForCausalLM
from transformers import AutoTokenizer, CLIPVisionModel, CLIPImageProcessor

# Robust CLIPVisionTower import
from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower


# --- Global MedSAM2 Model Initialization ---
_medsam2_model = None
_medsam2_predictor = None

DEFAULT_IMAGE_PERTURBATION_PARAMS = {
    'gaussian': {
        'mild': {'sigma_masked': 2.0},
        'severe': {'sigma_masked': 5.0},
    },
    'colorjitter': {
        'mild': {'strength_masked': 0.5},
        'severe': {'strength_masked': 1.5},
    },
}

def _initialize_medsam2_model(device: str, model_checkpoint: str, model_config: str):
    """Initializes the configured SAM 2 or MedSAM2 model and predictor once."""
    global _medsam2_model, _medsam2_predictor
    if _medsam2_model is None:
        print(f"Initializing segmentation model on device: {device}...")
        _medsam2_model = build_sam2(model_config, model_checkpoint, device=device)
        _medsam2_predictor = MedSAM2ImagePredictor(_medsam2_model)
        print("Segmentation model initialized.")

# --- Conditional Perturbation Functions ---

def apply_conditional_gaussian_noise(image_pil: Image.Image, mask_bool: np.ndarray, sigma_masked: float) -> Image.Image:
    """
    Applies Gaussian blur inside the foreground mask and preserves background pixels.
    """
    image_np = np.array(image_pil)
    image_float = image_np.astype(np.float32)
    channels = image_float.shape[-1]

    def _apply_gaussian_blur_to_channel(channel_arr: np.ndarray, sigma_val: float) -> np.ndarray:
        return scipy.ndimage.gaussian_filter(channel_arr, sigma=sigma_val)

    blurred_image_masked_full = np.zeros_like(image_float)

    for channel_index in range(channels):
        blurred_image_masked_full[..., channel_index] = _apply_gaussian_blur_to_channel(
            image_float[..., channel_index], sigma_masked
        )

    output_image_np = image_np.copy()
    output_image_np[mask_bool] = np.clip(
        blurred_image_masked_full[mask_bool], 0, 255
    ).astype(np.uint8)

    return Image.fromarray(output_image_np)


def apply_conditional_color_jitter(image_pil: Image.Image, mask_bool: np.ndarray, strength_masked: float) -> Image.Image:
    """
    Applies conditional ColorJitter (brightness, contrast, saturation, hue),
    only inside the foreground mask, preserving background pixels exactly.
    """
    image_np = np.array(image_pil)
    image_pil_local = Image.fromarray(image_np)

    BASE_BRIGHTNESS_MAX = 0.5
    BASE_CONTRAST_MAX = 0.5
    BASE_SATURATION_MAX = 0.5
    BASE_HUE_MAX = 0.2

    def _apply_jitter_with_strength(img_pil_input: Image.Image, strength_factor: float) -> Image.Image:
        brightness_max = min(BASE_BRIGHTNESS_MAX * strength_factor, 1.0)
        contrast_max = min(BASE_CONTRAST_MAX * strength_factor, 1.0)
        saturation_max = min(BASE_SATURATION_MAX * strength_factor, 1.0)
        hue_max = min(BASE_HUE_MAX * strength_factor, 0.5)

        brightness_factor = random.uniform(max(0, 1 - brightness_max), 1 + brightness_max)
        contrast_factor = random.uniform(max(0, 1 - contrast_max), 1 + contrast_max)
        saturation_factor = random.uniform(max(0, 1 - saturation_max), 1 + saturation_max)
        hue_delta = random.uniform(-hue_max, hue_max)

        transforms_to_apply = []
        if brightness_max > 1e-6:
            transforms_to_apply.append(lambda img: ImageEnhance.Brightness(img).enhance(brightness_factor))
        if contrast_max > 1e-6:
            transforms_to_apply.append(lambda img: ImageEnhance.Contrast(img).enhance(contrast_factor))
        if saturation_max > 1e-6:
            transforms_to_apply.append(lambda img: ImageEnhance.Color(img).enhance(saturation_factor))
        if abs(hue_delta) > 1e-6:
            def _apply_hue(img: Image.Image) -> Image.Image:
                hsv_img = img.convert('HSV')
                h, s, v = hsv_img.split()
                h_np = np.array(h, dtype=np.float32)
                h_np = (h_np + hue_delta * 255.0) % 256.0
                h = Image.fromarray(h_np.astype(np.uint8))
                return Image.merge('HSV', (h, s, v)).convert('RGB')
            transforms_to_apply.append(_apply_hue)

        random.shuffle(transforms_to_apply)
        jittered_img = img_pil_input
        for transform_func in transforms_to_apply:
            jittered_img = transform_func(jittered_img)
        return jittered_img

    jittered_masked_pil = _apply_jitter_with_strength(image_pil_local, strength_masked)
    jittered_masked_np = np.array(jittered_masked_pil)

    output_image_np = image_np.copy()
    output_image_np[mask_bool] = jittered_masked_np[mask_bool]

    return Image.fromarray(output_image_np)

# --- MedSAM2 Mask Selection Logic ---
def _get_medsam2_foreground_mask(image_np: np.ndarray, predictor: MedSAM2ImagePredictor) -> Optional[np.ndarray]:
    """
    Selects a predicted foreground mask without expanding it to a bounding box.
    Prefer masks covering less than half the image, ranked by prediction score.
    Otherwise select the smallest nonempty mask, or return None if none is valid.
    """
    predictor.set_image(image_np)
    
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            all_masks, all_scores, _ = predictor.predict()
    except Exception as e:
        print(f"Error during MedSAM2 prediction: {e}")
        return None

    if all_masks.shape[0] == 0: 
        return None

    image_height, image_width = image_np.shape[:2]
    total_image_area = image_height * image_width
    half_image_area = total_image_area / 2.0

    candidate_masks_less_than_half = []
    smallest_mask_area = float('inf')
    smallest_mask = None

    for mask_index in range(len(all_masks)):
        score = all_scores[mask_index]
        original_mask = all_masks[mask_index]
        original_mask_bool = original_mask.astype(bool)
        mask_area = np.count_nonzero(original_mask_bool)
        if mask_area == 0:
            continue

        if mask_area < half_image_area:
            candidate_masks_less_than_half.append((score, original_mask_bool))
        
        if mask_area < smallest_mask_area:
            smallest_mask_area = mask_area
            smallest_mask = original_mask_bool

    if candidate_masks_less_than_half:
        # Choose the one with the highest score among those less than half
        candidate_masks_less_than_half.sort(key=lambda x: x[0], reverse=True)
        return candidate_masks_less_than_half[0][1]
    elif smallest_mask is not None:
        # Fallback: if no mask is less than half, choose the one with the smallest area
        return smallest_mask
    
    return None # No valid mask found


def reset_analysis_state():
    """Reset analysis state to ensure reproducibility"""
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    np.random.seed(42)
    random.seed(42)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    torch.cuda.empty_cache()

class LLaVAMedMIAAnalyzer:
    def __init__(self, model_path: str, vision_tower_path: str, medsam2_checkpoint: str, medsam2_config: str, gpu_id: int = 0):
        self.model_path = model_path
        self.vision_tower_path = vision_tower_path
        self.gpu_id = gpu_id
        self.device = f"cuda:{gpu_id}" 
        
        torch.cuda.set_device(gpu_id)
        
        self._load_model()
        _initialize_medsam2_model(self.device, medsam2_checkpoint, medsam2_config) # Initialize MedSAM2
        self.medsam2_predictor = _medsam2_predictor # Assign the global predictor

    def _load_model(self):
        print("Loading LLaVA-Med model...")
        disable_torch_init()
        try:
            print("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, model_max_length=2048, padding_side="right", use_fast=False
            )
            
            print("Configuring float16 data type...")

            print("Loading LlavaMistralForCausalLM model (using float16)...")
            self.model = LlavaMistralForCausalLM.from_pretrained(
                self.model_path, 
                torch_dtype=torch.float16,
                device_map={"": self.device},
                low_cpu_mem_usage=True
            )
            
            self._setup_special_tokens()
            self._setup_vision_tower()
            self.conv_mode = "mistral_instruct"
            print("LLaVA-Med model loaded successfully!")
        except Exception as e:
            print(f"Model loading failed: {e}")
            raise e
    
    def _setup_special_tokens(self):
        mm_use_im_start_end = getattr(self.model.config, "mm_use_im_start_end", False)
        mm_use_im_patch_token = getattr(self.model.config, "mm_use_im_patch_token", True)
        if mm_use_im_patch_token:
            self.tokenizer.add_tokens([DEFAULT_IMAGE_TOKEN], special_tokens=True)
        if mm_use_im_start_end:
            self.tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        self.model.resize_token_embeddings(len(self.tokenizer))
    
    def _setup_vision_tower(self):
        print("Configuring vision components...")
        if not self.vision_tower_path:
            raise ValueError("vision_tower_path must be provided to load the vision tower.")
        if hasattr(self.model, "config"):
            self.model.config.mm_vision_tower = self.vision_tower_path
        Args = type("Args", (), {})  
        args = Args()
        cfg = getattr(self.model, "config", None)
        setattr(args, "mm_vision_select_layer", getattr(cfg, "mm_vision_select_layer", -2))
        setattr(args, "mm_vision_select_feature", getattr(cfg, "mm_vision_select_feature", "patch"))
        setattr(args, "image_aspect_ratio", getattr(cfg, "image_aspect_ratio", "pad"))
        vt = CLIPVisionTower(self.vision_tower_path, args, delay_load=False)
        vt = vt.to(self.device, dtype=torch.float16)
        if hasattr(self.model, "model"):
            self.model.model.vision_tower = vt
        else:
            self.model.vision_tower = vt
        if hasattr(vt, "image_processor") and vt.image_processor is not None:
            self.image_processor = vt.image_processor
        else:
            self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_path)
        projector = None
        if hasattr(self.model, "model") and hasattr(self.model.model, "mm_projector"):
            projector = self.model.model.mm_projector
            self.model.model.mm_projector = projector.to(self.device, dtype=torch.float16)
        elif hasattr(self.model, "mm_projector"):
            projector = self.model.mm_projector
            self.model.mm_projector = projector.to(self.device, dtype=torch.float16)
        print("✓ Vision components loaded.")
    
    def _load_image(self, image_path: Union[str, Image.Image]) -> Image.Image:
        if isinstance(image_path, str):
            if not Path(image_path).exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")
            image = Image.open(image_path).convert("RGB")
        elif isinstance(image_path, Image.Image):
            image = image_path.convert("RGB")
        else:
            raise ValueError("image_path must be a file path string or PIL Image object.")
        return image
    
    def generate_description(self, image: Image.Image, instruction: str, max_new_tokens: int = 512) -> str:
        qs = instruction
        image_token_se = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
        if IMAGE_PLACEHOLDER in qs:
            qs = re.sub(IMAGE_PLACEHOLDER, image_token_se if self.model.config.mm_use_im_start_end else DEFAULT_IMAGE_TOKEN, qs)
        else:
            if "<image>" in qs:
                qs = qs.replace("<image>", image_token_se if self.model.config.mm_use_im_start_end else DEFAULT_IMAGE_TOKEN)
            else:
                qs = (image_token_se if self.model.config.mm_use_im_start_end else DEFAULT_IMAGE_TOKEN) + "\n" + qs
        
        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        
        images = [image]
        image_sizes = [x.size for x in images]
        images_tensor = process_images(images, self.image_processor, self.model.config).to(device=self.device, dtype=torch.float16)
        
        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        input_ids = input_ids.unsqueeze(0).to(self.device)
        
        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids, images=images_tensor, image_sizes=image_sizes, do_sample=False, max_new_tokens=max_new_tokens, use_cache=True,
            )
        output_text = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        return output_text.split(conv.roles[1] + ":")[-1].strip() if conv.roles[1] + ":" in output_text else output_text

    def generate_answer_logits(self, image: Image.Image, instruction: str, max_new_tokens: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:
        self.model.eval()
        qs = instruction
        use_se = getattr(self.model.config, "mm_use_im_start_end", False)
        image_token_se = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
        if IMAGE_PLACEHOLDER in qs:
            qs = re.sub(IMAGE_PLACEHOLDER, image_token_se if use_se else DEFAULT_IMAGE_TOKEN, qs)
        else:
            if "<image>" in qs:
                qs = qs.replace("<image>", image_token_se if use_se else DEFAULT_IMAGE_TOKEN)
            else:
                qs = (image_token_se if use_se else DEFAULT_IMAGE_TOKEN) + "\n" + qs
        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        prompt = conv.get_prompt()
        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt")
        input_ids = input_ids.unsqueeze(0).to(self.device)
        pil_img = image.convert("RGB")
        images = [pil_img]
        image_sizes = [x.size for x in images]
        images_tensor = process_images(images, self.image_processor, self.model.config).to(self.device, dtype=torch.float16)
        
        with torch.no_grad():
            gen_out = self.model.generate(
                inputs=input_ids, attention_mask=torch.ones_like(input_ids, dtype=torch.long, device=self.device),
                images=images_tensor, image_sizes=image_sizes, max_new_tokens=max_new_tokens,
                do_sample=False, temperature=1.0, output_scores=True, return_dict_in_generate=True, use_cache=False
            )
        scores = gen_out.scores
        seq = gen_out.sequences[0]
        T = len(scores)
        gen_ids = seq[-T:]                                    
        logits_stack = torch.stack(scores, dim=0).squeeze(1) 
        return logits_stack, gen_ids

    def compute_diffs_from_logits(self, logits_base: torch.Tensor, logits_perturbed: torch.Tensor) -> Dict[str, float]:
        """Returns the paper's gray-box membership score and auxiliary diagnostics."""
        T = min(logits_base.shape[0], logits_perturbed.shape[0])
        logits_base = logits_base[:T]
        logits_perturbed = logits_perturbed[:T]
        if T == 0:
            return {
                metric_name: float('nan')
                for metric_name in [
                    "prob_l1_mean", "graybox_membership_score", "logit_l2_mean",
                    "logit_l2_max", "kl_mean", "top1_change_rate", "entropy_diff_mean",
                ]
            }

        P = torch.nn.functional.softmax(logits_base, dim=-1)
        Q = torch.nn.functional.softmax(logits_perturbed, dim=-1)

        probability_l1_mean = torch.abs(Q - P).sum(dim=-1).mean().item()
        graybox_membership_score = -probability_l1_mean

        l2 = torch.norm(logits_base - logits_perturbed, dim=-1)           
        logit_l2_mean = l2.mean().item()
        logit_l2_max = l2.max().item()

        kl = torch.sum(P * (torch.log(P + 1e-12) - torch.log(Q + 1e-12)), dim=-1)
        kl_mean = kl.mean().item()

        top1_base = torch.argmax(P, dim=-1)
        top1_pert = torch.argmax(Q, dim=-1)
        top1_change_rate = (top1_base != top1_pert).float().mean().item()

        H_P = -torch.sum(P * torch.log(P + 1e-12), dim=-1)
        H_Q = -torch.sum(Q * torch.log(Q + 1e-12), dim=-1)
        entropy_diff_mean = torch.mean(torch.abs(H_Q - H_P)).item()

        return {
            "prob_l1_mean": probability_l1_mean,
            "graybox_membership_score": graybox_membership_score,
            "logit_l2_mean": logit_l2_mean, "logit_l2_max": logit_l2_max, "kl_mean": kl_mean,
            "top1_change_rate": top1_change_rate, "entropy_diff_mean": entropy_diff_mean,
        }
        
    def analyze_conditional_image_perturbations(
        self,
        json_file: str,
        image_base_path: Optional[str],
        output_dir_text: Optional[str],
        output_dir_logits: Optional[str],
        max_samples: Optional[int],
        domain: str = 'unknown',
        perturbation_params: Dict[str, Dict[str, Any]] = None,
        max_new_tokens_text: int = 512,
        max_new_tokens_logits: int = 16
    ):
        """
        Reads data in batches from a JSON file, segments images using MedSAM2, then applies conditional perturbations
        (Gaussian, ColorJitter), each at mild and severe intensity, only to the foreground.
        It generates text descriptions and calculates Logits difference metrics,
        saving them to separate JSON files.
        """
        if perturbation_params is None:
            # Default parameters if not provided
            perturbation_params = DEFAULT_IMAGE_PERTURBATION_PARAMS

        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if max_samples:
            data = data[:max_samples]
        
        all_text_results = []
        all_logits_results = []
        
        if output_dir_text:
            Path(output_dir_text).mkdir(parents=True, exist_ok=True)
        if output_dir_logits:
            Path(output_dir_logits).mkdir(parents=True, exist_ok=True)

        print(f"Starting batch processing for conditional image perturbation analysis, {len(data)} samples in total...")
        for data_idx, data_item in enumerate(tqdm(data, desc="Processing samples")):
            item_id = data_item.get('id', f'unknown_id_{data_idx}')

            image_path = None
            if 'Image_path' in data_item:
                image_path = data_item['Image_path']
            elif 'image' in data_item:
                image_path = os.path.join(image_base_path, data_item['image']) if image_base_path else None
            
            if not image_path:
                print(f"Warning: Sample {item_id} image path could not be determined. Skipping this sample.")
                continue

            original_instruction = data_item.get('instruction') or data_item.get('text')
            if not original_instruction:
                print(f"Warning: Sample {item_id} instruction could not be determined. Skipping this sample.")
                continue

            try:
                original_image_pil = self._load_image(image_path)
                original_image_np = np.array(original_image_pil)
                
                # --- Reset state for current sample ---
                reset_analysis_state()

                # --- 1. Baseline Generation (Original Image + Original Instruction) ---
                print(f"  Sample {item_id}: Generating baseline description and logits...")
                baseline_description = self.generate_description(original_image_pil, original_instruction, max_new_tokens=max_new_tokens_text)
                logits_base, gen_ids_base = self.generate_answer_logits(original_image_pil, original_instruction, max_new_tokens=max_new_tokens_logits)
                
                P_base = torch.nn.functional.softmax(logits_base, dim=-1)
                H_base = -torch.sum(P_base * torch.log(P_base + 1e-12), dim=-1)
                baseline_logits_metrics = {
                    "mean_entropy": H_base.mean().item(),
                    "max_entropy": H_base.max().item(),
                    "min_entropy": H_base.min().item(),
                    "generated_tokens": self.tokenizer.decode(gen_ids_base.tolist(), skip_special_tokens=True)
                }
                torch.cuda.empty_cache()

                # --- 2. MedSAM2 Segmentation and Mask Selection ---
                print(f"  Sample {item_id}: Performing MedSAM2 segmentation...")
                selected_mask_bool = _get_medsam2_foreground_mask(original_image_np, self.medsam2_predictor)
                
                if selected_mask_bool is None:
                    print(f"Warning: Sample {item_id} no valid MedSAM2 mask found. Skipping image perturbations.")
                    # Still record baseline, but mark perturbations as skipped
                    text_item = data_item.copy()
                    text_item['original_instruction'] = original_instruction
                    text_item['baseline_output_text'] = baseline_description
                    text_item['perturbation_results'] = {'skipped': 'No valid MedSAM2 mask found'}
                    all_text_results.append(text_item)

                    logits_item = data_item.copy()
                    logits_item['original_instruction'] = original_instruction
                    logits_item['baseline_logits_metrics'] = baseline_logits_metrics
                    logits_item['perturbation_metrics'] = {'skipped': 'No valid MedSAM2 mask found'}
                    all_logits_results.append(logits_item)
                    continue # Skip to next sample if no mask

                # --- 3. Apply Conditional Perturbations ---
                perturbation_types = ['gaussian', 'colorjitter'] 
                
                current_text_item = data_item.copy()
                current_text_item['original_instruction'] = original_instruction
                current_text_item['baseline_output_text'] = baseline_description
                current_text_item['perturbation_results'] = {}

                current_logits_item = data_item.copy()
                current_logits_item['original_instruction'] = original_instruction
                current_logits_item['baseline_logits_metrics'] = baseline_logits_metrics
                current_logits_item['perturbation_metrics'] = {}

                for p_type, severity in (
                    (perturbation_type, intensity)
                    for perturbation_type in perturbation_types
                    for intensity in ('mild', 'severe')
                ):
                    perturbation_name = f'{p_type}_{severity}'
                    print(f"  Sample {item_id}: Applying {perturbation_name} perturbation...")
                    params = perturbation_params[p_type][severity]
                    perturbed_image_pil = None

                    reset_analysis_state() # Reset state before each perturbation application

                    if p_type == 'gaussian':
                        perturbed_image_pil = apply_conditional_gaussian_noise(
                            original_image_pil, selected_mask_bool, 
                            params['sigma_masked']
                        )
                    elif p_type == 'colorjitter':
                        try:
                            perturbed_image_pil = apply_conditional_color_jitter(
                                original_image_pil, selected_mask_bool, 
                                params['strength_masked']
                            )
                        except Exception as e:
                            print(f"ERROR: Failed to apply colorjitter for sample {item_id}: {e}")
                            traceback.print_exc()
                            perturbed_image_pil = None

                    
                    if perturbed_image_pil:
                        # Generate perturbed text description
                        perturbed_description = self.generate_description(perturbed_image_pil, original_instruction, max_new_tokens=max_new_tokens_text)
                        current_text_item['perturbation_results'][perturbation_name] = {
                            'perturbed_output_text': perturbed_description,
                            'params': params
                        }
                        
                        # Calculate perturbed Logits metrics
                        reset_analysis_state() # Reset state before logits generation
                        logits_perturbed, gen_ids_perturbed = self.generate_answer_logits(perturbed_image_pil, original_instruction, max_new_tokens=max_new_tokens_logits)
                        diff_metrics = self.compute_diffs_from_logits(logits_base, logits_perturbed)
                        diff_metrics['perturbed_generated_tokens'] = self.tokenizer.decode(gen_ids_perturbed.tolist(), skip_special_tokens=True)
                        current_logits_item['perturbation_metrics'][perturbation_name] = {
                            'metrics': diff_metrics,
                            'params': params
                        }
                    else:
                        print(f"  Warning: {p_type} perturbation failed for sample {item_id}. Skipping further processing for this perturbation type.")
                        current_text_item['perturbation_results'][perturbation_name] = {'error': f'{perturbation_name} perturbation failed (returned None or exception)'}
                        current_logits_item['perturbation_metrics'][perturbation_name] = {'error': f'{perturbation_name} perturbation failed (returned None or exception)'}
                    
                    torch.cuda.empty_cache()

                all_text_results.append(current_text_item)
                all_logits_results.append(current_logits_item)

            except FileNotFoundError:
                print(f"Error: Sample {item_id} image file not found {image_path}")
                error_item = data_item.copy()
                error_item['error'] = f'Image file not found: {image_path}'
                all_text_results.append(error_item)
                all_logits_results.append(error_item)
            except Exception as e:
                print(f"Error: Sample {item_id} processing failed: {e}")
                traceback.print_exc()
                error_item = data_item.copy()
                error_item['error'] = str(e)
                all_text_results.append(error_item)
                all_logits_results.append(error_item)
        
        # Save results
        if output_dir_text:
            output_file_path_text = Path(output_dir_text) / f"conditional_image_text_generations_float16_gaussian_colorjitter_{domain}.json"
            with open(output_file_path_text, 'w', encoding='utf-8') as f:
                json.dump(all_text_results, f, ensure_ascii=False, indent=2, default=str)
            print(f"All conditional image perturbation text generation results saved to: {output_file_path_text}")
        
        if output_dir_logits:
            output_file_path_logits = Path(output_dir_logits) / f"conditional_image_logits_metrics_float16_gaussian_colorjitter_{domain}.json"
            with open(output_file_path_logits, 'w', encoding='utf-8') as f:
                json.dump(all_logits_results, f, ensure_ascii=False, indent=2, default=str)
            print(f"All conditional image perturbation Logits metrics results saved to: {output_file_path_logits}")
        
        return all_text_results, all_logits_results

def main():
    # --- Configuration ---
    # Model Paths
    model_path = "path/to/your/llava-med-v1.5-mistral-7b"
    vision_tower_path = "path/to/your/clip-vit-large-patch14-336"
    
    # MedSAM2 Paths - IMPORTANT: Adjust these paths to your actual MedSAM2 model checkpoint and config file
    medsam2_checkpoint = "path/to/your/MedSAM2_latest.pt"
    medsam2_config = "configs/sam2.1/sam2.1_hiera_t.yaml"
    
    # Domains to process
    domains_to_process = ['chest_xray', 'mri', 'ct_scan', 'histology','gross']

    # Perturbation Parameters (Adjust as needed)
    perturbation_params = DEFAULT_IMAGE_PERTURBATION_PARAMS

    # --- Initialization ---
    print("Initializing LLaVA-Med analyzer...")
    analyzer = LLaVAMedMIAAnalyzer(model_path, vision_tower_path, medsam2_checkpoint, medsam2_config, gpu_id=0) 
    analyzer.model.eval() 
    
    print("=" * 80)
    print("LLaVA-Med Conditional Image Perturbation Analysis (Float16, MedSAM2 + Gaussian/ColorJitter)")
    print("=" * 80)

    # Define configurations to loop through
    splits = ["test"] # Removed robustness_types loop

    all_configurations_results = {} # Store results for all configurations

    # --- Main Loop ---
    for split in splits:
        # Update base_output_dir path, reflecting the current split
        base_output_dir_for_config = f"path/to/your/output_directory/MedMIA_medical_image_{split}"
        
        # Define output subdirectories under the current config's base dirs
        output_dir_text_base = os.path.join(base_output_dir_for_config, "text_generations")
        output_dir_logits_base = os.path.join(base_output_dir_for_config, "logits_metrics")

        print(f"\n{'=' * 80}")
        print(f"Starting to process configuration: Dataset Split='{split}'")
        print(f"{'=' * 80}")

        current_config_domain_results = {} # Store results for all domains under current config

        for domain in domains_to_process:
            reset_analysis_state() # Reset state before each domain
            
            # Data Paths (adjust according to your actual dataset structure)
            if split == "train":
                json_file = f"path/to/your/dataset/train_data/{domain}_filtered_conversations_random_100.json"
                image_base_path = f"path/to/your/dataset/train_data_robustness/{domain}" # Removed robustness_type
            elif split == "test":
                json_file = f"path/to/your/dataset/non_train_data/gen_conversations/Category_{domain}_conversation_random_100.json"
                image_base_path = f"path/to/your/dataset/non_train_data_robustness/merge2/Category_{domain}" # Removed robustness_type
            else:
                raise ValueError(f"Unknown dataset split type: {split}")
            
            # Create domain-specific subdirectories for output under the current config's base dirs
            output_dir_text_domain = os.path.join(output_dir_text_base, domain)
            output_dir_logits_domain = os.path.join(output_dir_logits_base, domain)
            
            Path(output_dir_text_domain).mkdir(parents=True, exist_ok=True)
            Path(output_dir_logits_domain).mkdir(parents=True, exist_ok=True)

            print(f"\n--- Starting to process domain: {domain} (Split: {split}) ---")
            print(f"  JSON file path: {json_file}")
            print(f"  Image folder path: {image_base_path}")
            print(f"  Text output directory: {output_dir_text_domain}")
            print(f"  Logits output directory: {output_dir_logits_domain}")
            
            text_results, logits_results = analyzer.analyze_conditional_image_perturbations(
                json_file=json_file,
                image_base_path=image_base_path,
                output_dir_text=output_dir_text_domain,
                output_dir_logits=output_dir_logits_domain,
                max_samples=None,  # Set to None to process all samples
                domain=domain,
                perturbation_params=perturbation_params,
                max_new_tokens_text=512,
                max_new_tokens_logits=16
            )
            
            # --- Summary for current domain and configuration ---
            print("\n" + "=" * 50)
            print(f"Domain {domain} Conditional Image Perturbation Analysis Summary (Split: {split})")
            print("=" * 50)
            
            successful_text_items = [r for r in text_results if 'error' not in r]
            failed_text_items = [r for r in text_results if 'error' in r]
            successful_logits_items = [r for r in logits_results if 'error' not in r]
            failed_logits_items = [r for r in logits_results if 'error' in r]

            print(f"Number of successfully processed samples (text): {len(successful_text_items)}")
            print(f"Number of failed samples (text): {len(failed_text_items)}")
            print(f"Number of successfully processed samples (Logits): {len(successful_logits_items)}")
            print(f"Number of failed samples (Logits): {len(failed_logits_items)}")
            
            if successful_text_items:
                sample_text_result = successful_text_items[0]
                print(f"\nText generation sample example (ID: {sample_text_result['id']}):")
                print(f"  Original instruction: {sample_text_result.get('original_instruction', 'N/A')}")
                print(f"  Baseline description: {sample_text_result.get('baseline_output_text', 'N/A')}")
                for p_type, res in sample_text_result.get('perturbation_results', {}).items():
                    if 'perturbed_output_text' in res:
                        print(f"  {p_type.capitalize()} perturbation description: {res['perturbed_output_text']}")
            
            if successful_logits_items:
                sample_logits_result = successful_logits_items[0]
                print(f"\nLogits metrics sample example (ID: {sample_logits_result['id']}):")
                print(f"  Baseline generated tokens: {sample_logits_result['baseline_logits_metrics'].get('generated_tokens', 'N/A')}")
                for p_type, res in sample_logits_result.get('perturbation_metrics', {}).items():
                    if 'metrics' in res:
                        print(f"  {p_type.capitalize()} perturbation generated tokens: {res['metrics'].get('perturbed_generated_tokens', 'N/A')}")
                        print(f"  {p_type.capitalize()} gray-box membership score: {res['metrics']['graybox_membership_score']:.4f}")
            
            if failed_text_items or failed_logits_items:
                print(f"\nFailed samples:")
                for failed in (failed_text_items + failed_logits_items)[:5]:
                    print(f"  ID: {failed.get('id', 'N/A')}, Error: {failed['error']}")
            
            print(f"\n--- Domain {domain} processing complete (Split: {split}) ---\n")
        
        # Store results for the current configuration
        config_key = f"{split}" # Removed robustness_type from config_key
        all_configurations_results[config_key] = current_config_domain_results

    print("\n" + "=" * 80)
    print("All configurations and domain conditional image perturbation analyses complete!")
    print("=" * 80)

if __name__ == "__main__":
    main()
