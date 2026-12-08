import torch
import sys
import re
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import json

import statistics # Kept in case used elsewhere
import os
import random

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

from llava.model import LlavaMistralForCausalLM
from transformers import AutoTokenizer, CLIPVisionModel, CLIPImageProcessor

def reset_analysis_state():
    """Reset analysis state to ensure reproducibility"""
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    np.random.seed(42)
    random.seed(42)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    torch.cuda.empty_cache()

    print("✓ Analysis state reset")

class LLaVAMedMIAAnalyzer:
    def __init__(self, model_path, vision_tower_path=None, gpu_id=0):
        """
        LLaVA-Med Membership Inference Attack Analyzer
        
        Args:
            model_path: LLaVA-Med model path
            vision_tower_path: CLIP vision tower path (optional)
            gpu_id: GPU device ID
        """
        self.model_path = model_path
        self.vision_tower_path = vision_tower_path
        self.gpu_id = gpu_id
        self.device = f"cuda:{gpu_id}"
        
        torch.cuda.set_device(gpu_id)
        
        self._load_model()
        
    def _load_model(self):
        """Load LLaVA-Med model"""
        print("Loading LLaVA-Med model...")
        
        disable_torch_init()
        
        try:
            print("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                model_max_length=2048,
                padding_side="right",
                use_fast=False
            )
            
            print("Loading LlavaMistralForCausalLM model...")
            self.model = LlavaMistralForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16,
                device_map={"": self.device},
                low_cpu_mem_usage=True
            )
            
            self.model = self.model.to(self.device)
            
            self._setup_special_tokens()
            
            self._setup_vision_tower()
            
            self.conv_mode = "mistral_instruct"
            
            print("LLaVA-Med model loaded successfully!")
            
        except Exception as e:
            print(f"Model loading failed: {e}")
            raise e
    
    def _setup_special_tokens(self):
        """Setup special tokens"""
        mm_use_im_start_end = getattr(self.model.config, "mm_use_im_start_end", False)
        mm_use_im_patch_token = getattr(self.model.config, "mm_use_im_patch_token", True)
        
        if mm_use_im_patch_token:
            self.tokenizer.add_tokens([DEFAULT_IMAGE_TOKEN], special_tokens=True)
        if mm_use_im_start_end:
            self.tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
        
        self.model.resize_token_embeddings(len(self.tokenizer))
    
    def _setup_vision_tower(self):
        """Setup vision tower"""
        print("Configuring vision components...")
        
        vision_tower = self.model.get_vision_tower()
        
        if not vision_tower.is_loaded:
            print("Loading vision tower...")
            vision_tower.load_model()
        
        vision_tower = vision_tower.to(device=self.device, dtype=torch.float16)
        self.image_processor = vision_tower.image_processor
        
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'mm_projector'):
            self.model.model.mm_projector = self.model.model.mm_projector.to(device=self.device, dtype=torch.float16)
        elif hasattr(self.model, 'mm_projector'):
            self.model.mm_projector = self.model.mm_projector.to(device=self.device, dtype=torch.float16)
    
    def _load_image(self, image_path):
        """Load image"""
        if isinstance(image_path, str):
            if not Path(image_path).exists():
                raise FileNotFoundError(f"Image file not found: {image_path}")
            image = Image.open(image_path).convert("RGB")
        elif isinstance(image_path, Image.Image):
            image = image_path.convert("RGB")
        else:
            raise ValueError("image_path must be a file path string or PIL Image object")
        
        return image
    
    def get_meta_metrics(self, input_ids, probabilities, log_probabilities):
        """
        Calculate various statistical metrics, retaining only entropy.
        """
        # Entropy
        # Calculate entropy for each token, then average
        entropies = -torch.sum(probabilities * log_probabilities, dim=-1)
        
        return {
            'entropies': entropies.mean().item(),
        }
    
    def get_img_metric(self, original_metrics): 
        """
        Integrate metrics from original data, retaining only 'original_entropy'.
        
        Args:
            original_metrics: Metrics for the original image (now only contains 'entropies')
        """
        combined_metrics = {
            'original_entropy': original_metrics['entropies'],
        }
        
        return combined_metrics

    def generate_response(self, image: Image.Image, instruction: str, max_new_tokens: int = 512) -> str:
        """
        Generate a text description based on the image and instruction.
        """
        qs = instruction
        image_token_se = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
        
        # Unified handling of <image> placeholder
        if IMAGE_PLACEHOLDER in qs:
            if self.model.config.mm_use_im_start_end:
                qs = re.sub(IMAGE_PLACEHOLDER, image_token_se, qs)
            else:
                qs = re.sub(IMAGE_PLACEHOLDER, DEFAULT_IMAGE_TOKEN, qs)
        elif "<image>" in qs:
            if self.model.config.mm_use_im_start_end:
                qs = qs.replace("<image>", image_token_se)
            else:
                qs = qs.replace("<image>", DEFAULT_IMAGE_TOKEN)
        else:
            if self.model.config.mm_use_im_start_end:
                qs = image_token_se + "\n" + qs
            else:
                qs = DEFAULT_IMAGE_TOKEN + "\n" + qs
        
        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], None) # Model generates the response
        prompt = conv.get_prompt()
        
        images = [image]
        image_sizes = [x.size for x in images]
        images_tensor = process_images(
            images,
            self.image_processor,
            self.model.config
        ).to(device=self.device, dtype=torch.float16)
        
        input_ids = tokenizer_image_token(
            prompt, 
            self.tokenizer, 
            IMAGE_TOKEN_INDEX, 
            return_tensors="pt"
        )
        input_ids = input_ids.unsqueeze(0).to(self.device)
        
        # Generation parameters
        generation_config = {
            "do_sample": True,
            "temperature": 0.2,
            "max_new_tokens": max_new_tokens,
            "top_p": 0.9,
            "num_beams": 1,
            "use_cache": True,
        }

        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids,
                images=images_tensor,
                image_sizes=image_sizes,
                **generation_config
            )
        
        output_text = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        
        # Extract only the assistant's response part
        if conv.roles[1] + ":" in output_text:
            generated_text = output_text.split(conv.roles[1] + ":")[-1].strip()
        else:
            # Fallback if the role token is not found, take everything after the last user message
            user_role_with_colon = conv.roles[0] + ":"
            if user_role_with_colon in output_text:
                parts = output_text.split(user_role_with_colon)
                if len(parts) > 1:
                    generated_text = parts[-1].strip()
                else:
                    generated_text = output_text.strip()
            else:
                generated_text = output_text.strip()
            
        return generated_text

    def mod_infer_cumulative(self, image, instruction, label_des):
        """
        Cumulative inference: calculate probability distribution metrics for the 'img_inst' segment only.
        
        Args:
            image: PIL Image object
            instruction: Instruction text
            label_des: Ground truth answer/description text (used to build the full prompt for logits,
                       but metrics are only calculated for the instruction part)
        
        Returns:
            dict: Dictionary containing only 'entropies'
        """
        # Construct prompt text - handle <image> token in instruction
        qs = instruction
        image_token_se = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
        
        if IMAGE_PLACEHOLDER in qs:
            if self.model.config.mm_use_im_start_end:
                qs = re.sub(IMAGE_PLACEHOLDER, image_token_se, qs)
            else:
                qs = re.sub(IMAGE_PLACEHOLDER, DEFAULT_IMAGE_TOKEN, qs)
        else:
            # If instruction contains <image>, replace it
            if "<image>" in qs:
                if self.model.config.mm_use_im_start_end:
                    qs = qs.replace("<image>", image_token_se)
                else:
                    qs = qs.replace("<image>", DEFAULT_IMAGE_TOKEN)
            else:
                # If no image token, add it at the beginning
                if self.model.config.mm_use_im_start_end:
                    qs = image_token_se + "\n" + qs
                else:
                    qs = DEFAULT_IMAGE_TOKEN + "\n" + qs
        
        # Construct full conversation (including ground truth answer)
        # label_des is included here because the original code always builds the full prompt to get logits, then slices. We follow this behavior.
        conv = conv_templates[self.conv_mode].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], label_des) # Still include label_des to get logits for the full sequence
        prompt = conv.get_prompt()[:-4]  # Remove the final end token
        
        # Add diagnostic information
        print(f"[DEBUG] Target analysis part: img_inst (hardcoded)")
        print(f"[DEBUG] Full prompt length: {len(prompt)}")
        print(f"[DEBUG] Instruction: {instruction[:50]}...")
        print(f"[DEBUG] Ground truth answer: {label_des[:50]}...")
        
        # Process image
        images = [image]
        image_sizes = [x.size for x in images]
        images_tensor = process_images(
            images,
            self.image_processor,
            self.model.config
        ).to(device=self.device, dtype=torch.float16)
        
        # Process text tokenization
        input_ids = tokenizer_image_token(
            prompt, 
            self.tokenizer, 
            IMAGE_TOKEN_INDEX, 
            return_tensors="pt"
        )
        
        input_ids = input_ids.unsqueeze(0).to(self.device)
        
        print(f"[DEBUG] Input IDs shape: {input_ids.shape}")
        
        # Get model output (logits)
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                images=images_tensor,
                image_sizes=image_sizes
            )
        
        # Encode different parts to determine boundaries
        instruction_encoding = self.tokenizer(instruction, return_tensors="pt", add_special_tokens=False).to(self.device).input_ids
        label_encoding = self.tokenizer(label_des, return_tensors="pt", add_special_tokens=False).to(self.device).input_ids
        
        # Get logits
        logits = outputs.logits
        print(f"[DEBUG] Logits shape: {logits.shape}")
        print(f"[DEBUG] Instruction encoding shape: {instruction_encoding.shape}")
        print(f"[DEBUG] Label encoding shape: {label_encoding.shape}")
        
        # Find position of image token in input_ids
        img_token_pos = (input_ids[0] == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]
        
        if len(img_token_pos) == 0:
            print("[WARNING] IMAGE_TOKEN_INDEX not found. Cannot accurately calculate img_inst segment. Returning default values.")
            return self._get_default_metrics()

        img_start_in_input_ids = img_token_pos[0].item()
        
        # Infer number of image patches
        img_patch_count = logits.shape[1] - input_ids.shape[1] + 1
        print(f"[DEBUG] Inferred image patch count: {img_patch_count}")

        img_start_in_logits = img_start_in_input_ids
        img_end_in_logits = img_start_in_input_ids + img_patch_count
        
        inst_start_in_logits = img_end_in_logits
        
        inst_len = instruction_encoding.shape[1]
        
        inst_end_in_logits = min(inst_start_in_logits + inst_len, logits.shape[1])
        
        # Slice for 'img_inst': image part + instruction part
        img_logits_part = logits[0, img_start_in_logits:img_end_in_logits, :]
        inst_logits_part = logits[0, inst_start_in_logits:inst_end_in_logits, :]
        
        logits_slice = torch.cat([img_logits_part, inst_logits_part], dim=0)
        
        # Construct corresponding input_ids
        img_input_ids_part = torch.full((img_logits_part.shape[0],), IMAGE_TOKEN_INDEX, device=self.device)
        
        # Ensure inst_input_ids_part length matches inst_logits_part
        inst_input_ids_part = input_ids[0, img_start_in_input_ids + 1 : img_start_in_input_ids + 1 + (inst_end_in_logits - inst_start_in_logits)]
        
        # Re-check and adjust length if necessary
        if inst_input_ids_part.shape[0] != inst_logits_part.shape[0]:
            min_len = min(inst_input_ids_part.shape[0], inst_logits_part.shape[0])
            if min_len > 0:
                inst_logits_part = inst_logits_part[:min_len]
                inst_input_ids_part = inst_input_ids_part[:min_len]
                logits_slice = torch.cat([img_logits_part, inst_logits_part], dim=0) # Re-concatenate if adjusted
            else:
                print(f"[WARNING] img_inst instruction part has no valid tokens, returning default values")
                return self._get_default_metrics()
        
        input_ids_slice = torch.cat([img_input_ids_part, inst_input_ids_part], dim=0)
        
        print(f"[DEBUG] Image+Instruction part - Image: {img_logits_part.shape[0]}, Instruction: {inst_logits_part.shape[0]}")
        print(f"[DEBUG] Final slice shape - Logits: {logits_slice.shape}, Input IDs: {input_ids_slice.shape}")
        
        # Ensure dimensions match and are not empty
        if logits_slice is None or input_ids_slice is None or logits_slice.shape[0] == 0 or input_ids_slice.shape[0] == 0:
            print(f"[WARNING] img_inst part has no valid tokens or slicing failed, returning default values")
            return self._get_default_metrics()

        if logits_slice.shape[0] != input_ids_slice.shape[0]:
            min_len = min(logits_slice.shape[0], input_ids_slice.shape[0])
            if min_len > 0:
                logits_slice = logits_slice[:min_len]
                input_ids_slice = input_ids_slice[:min_len]
            else:
                print(f"[WARNING] img_inst part has no valid tokens after adjustment, returning default values")
                return self._get_default_metrics()
        
        # Calculate probabilities
        probabilities = torch.nn.functional.softmax(logits_slice, dim=-1)
        log_probabilities = torch.nn.functional.log_softmax(logits_slice, dim=-1)
        
        # Call the simplified get_meta_metrics
        return self.get_meta_metrics(input_ids_slice, probabilities, log_probabilities)

    def _get_default_metrics(self):
        """Return default metric values, containing only entropy"""
        return {
            'entropies': 0.0,
        }

    def analyze_from_json_data_cumulative(self, data_item, image_folder):
        """
        Perform cumulative analysis from a JSON data item, calculating 'original_entropy' for the 'img_inst' segment only.
        Also saves the model's generated response.
        
        Args:
            data_item: JSON data item, containing id, image, text, gpt_answer fields
            image_folder: Path to the image folder
        
        Returns:
            dict: Dictionary containing MIA metrics and the model's generated response
        """
        # Reset analysis state before processing each sample
        reset_analysis_state()
        
        # 1. Extract data
        item_id = data_item.get('id', 'unknown')
        image_filename = data_item['image']
        instruction = data_item['text']
        label_des = data_item['gpt_answer'] # Still needed for prompt construction in mod_infer_cumulative
        
        # 2. Construct full image path
        image_path = os.path.join(image_folder, image_filename)
        
        print(f"Analyzing sample: {item_id}")
        print(f"Image file: {image_filename}")
        print(f"Instruction: {instruction[:100]}...")
        print(f"Ground truth answer: {label_des[:100]}...")
        
        # 3. Load image
        try:
            image = self._load_image(image_path)
        except FileNotFoundError:
            print(f"Error: Image file not found {image_path}")
            return {
                'id': item_id,
                'image_path': image_path,
                'instruction': instruction,
                'label_des': label_des,
                'error': f'Image file not found: {image_path}'
            }
        
        # 4. Get model's generated response (desp part)
        # Call generate_response to get the model's free-form generated response
        generated_response = ""
        try:
            print("\n" + "="*20 + " Generating model response " + "="*20)
            generated_response = self.generate_response(image, instruction, max_new_tokens=512)
            print(f"✓ Model response generation complete: {generated_response[:100]}...")
        except Exception as e:
            print(f"✗ Error generating model response: {e}")
            import traceback
            traceback.print_exc()
            generated_response = f"Error during generation: {e}"

        # 5. Analyze only the entropy for the 'img_inst' part
        goal_part = 'img_inst'
        all_results_for_img_inst = {}
        
        try:
            print(f"\n{'='*20} Analyzing part: {goal_part} {'='*20}")

            original_metrics = self.mod_infer_cumulative(image, instruction, label_des)
            
            
            # Integrate metrics (retaining only original_entropy)
            combined_metrics = self.get_img_metric(original_metrics) # Removed aug_metrics_list
            all_results_for_img_inst = combined_metrics
            
            print(f"✓ {goal_part} part analysis complete")
            
        except Exception as e:
            print(f"✗ Error analyzing part {goal_part}: {e}")
            import traceback
            traceback.print_exc()
            all_results_for_img_inst = {'error': str(e)}
        
        return {
            'id': item_id,
            'image_path': image_path,
            'instruction': instruction,
            'label_des': label_des,
            'model_generated_response': generated_response, # New keyword
            'metrics': {goal_part: all_results_for_img_inst} # Now only contains 'img_inst' -> 'original_entropy'
        }

    def batch_analyze_from_json_cumulative(self, json_file, image_folder, output_file=None, max_samples=None):
        """
        Perform batch cumulative analysis from a JSON file
        """
        # Read JSON data
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Limit number of samples to process
        if max_samples:
            data = data[:max_samples]
        
        results = []
        
        for data_item in tqdm(data, desc="Batch cumulative analysis"):
            try:
                result = self.analyze_from_json_data_cumulative(data_item, image_folder)
                results.append(result)
                
                # Clear GPU cache
                torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"Error analyzing sample {data_item.get('id', 'unknown')}: {e}")
                results.append({
                    'id': data_item.get('id', 'unknown'),
                    'error': str(e)
                })
        
        # Save results
        if output_file:
            # Ensure output directory exists
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2, default=str)
            print(f"Results saved to: {output_file}")
        
        return results

def main():
    """Main function: Reads data from JSON file and performs analysis"""
    
    # Model paths
    model_path = "path/to/your/llava-med-v1.5-mistral-7b"
    vision_tower_path = "path/to/your/clip-vit-large-patch14-336"
    
    # Initialize analyzer (usually only needs to be initialized once)
    print("Initializing LLaVA-Med analyzer...")
    analyzer = LLaVAMedMIAAnalyzer(model_path, vision_tower_path, gpu_id=0)
    analyzer.model.eval()
    
    # Define configurations to loop through
    domains_to_process = ['chest_xray', 'mri', 'ct_scan', 'histology','gross'] # Add more domains as needed
    splits = ["train", "test"]

    all_configurations_results = {} # To store results for all configurations

    for split in splits:
        for domain in domains_to_process: # Assuming you also want to iterate through domains
            print("\n" + "=" * 80)
            print(f"Starting to process configuration: Domain='{domain}', Dataset Split='{split}'")
            print("=" * 80)

            # Reset state at the beginning of each new configuration loop
            reset_analysis_state()

            # Dynamically set json_file and image_folder based on split
            if split == "train":
                json_file = f"path/to/your/dataset/train_data/{domain}_conversations.json"
                image_folder = f"path/to/your/dataset/train_data_/{domain}"
            elif split == "test":
                json_file = f"path/to/your/dataset/non_train_data/Category_{domain}_conversation.json"
                image_folder = f"path/to/your/dataset/non_train_data_/Category_{domain}"
            else:
                raise ValueError(f"Unknown dataset split type: {split}")
            
            # Dynamically generate output_file path
            output_base_dir = "path/to/your/output_folder"
            Path(output_base_dir).mkdir(parents=True, exist_ok=True) # Ensure output directory exists
            output_file = f"{output_base_dir}/mia_analyse_{split}_{domain}.json"

            print(f"JSON file path: {json_file}")
            print(f"Image folder path: {image_folder}")
            print(f"Output file path: {output_file}")
            
            # Batch analysis
            results = analyzer.batch_analyze_from_json_cumulative(
                json_file=json_file,
                image_folder=image_folder,
                output_file=output_file,
                max_samples=None  # Process all samples
            )
            
            # Print results summary
            print("\n" + "=" * 50)
            print(f"Analysis Results Summary (Domain: {domain}, Split: {split})")
            print("=" * 50)
            
            successful_analyses = [r for r in results if 'error' not in r]
            failed_analyses = [r for r in results if 'error' in r]
            
            print(f"Number of successfully analyzed samples: {len(successful_analyses)}")
            print(f"Number of failed samples: {len(failed_analyses)}")
            
            if successful_analyses:
                # Display results for the first successful sample
                sample_result = successful_analyses[0]
                print(f"\nSample example (ID: {sample_result['id']}):")
                
                # Access 'img_inst' key directly, as it's the only one
                img_inst_metrics = sample_result['metrics'].get('img_inst', {})
                
                if 'error' in img_inst_metrics:
                    print(f"  [IMG_INST PART]: Analysis failed - {img_inst_metrics['error']}")
                else:
                    print(f"  [IMG_INST PART]:")
                    print(f"    Original Entropy: {img_inst_metrics.get('original_entropy', 'N/A'):.4f}")
                
                print(f"  Model Generated Response: {sample_result.get('model_generated_response', 'N/A')[:100]}...")
            
            if failed_analyses:
                print(f"\nFailed samples:")
                for failed in failed_analyses[:5]:  # Display only the first 5 failed samples
                    print(f"  ID: {failed['id']}, Error: {failed['error']}")
            
            # Store results for the current configuration
            config_key = f"{domain}_{split}"
            all_configurations_results[config_key] = {
                "successful_count": len(successful_analyses),
                "failed_count": len(failed_analyses),
                "first_sample_result": successful_analyses[0] if successful_analyses else None
            }

    print("\n" + "=" * 80)
    print("All configurations and domain analyses complete!")
    print("=" * 80)

if __name__ == "__main__":
    main()
