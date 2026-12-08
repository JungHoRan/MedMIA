import json
import nltk
import os
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

# Ensure NLTK resources are ready
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    print("NLTK 'punkt' tokenizer not found. Downloading...")
    nltk.download('punkt')
    print("NLTK 'punkt' downloaded.")

class LocalBERTScore:
    def __init__(self, model_name_or_path: str = "bert-base-uncased"):
        """
        Initializes BERTScore calculator using a local or Hugging Face BERT model.
        """
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Loading model: {model_name_or_path} to device: {self.device}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
            self.model = AutoModel.from_pretrained(model_name_or_path)
        except Exception as e:
            raise RuntimeError(f"Failed to load model or tokenizer from '{model_name_or_path}': {e}")

        self.model.to(self.device)
        self.model.eval()
        
        print(f"Model '{model_name_or_path}' loaded successfully.")
    
    def get_embeddings(self, sentences):
        """
        Gets BERT embeddings for sentences.
        """
        if isinstance(sentences, str):
            sentences = [sentences]
        
        inputs = self.tokenizer(
            sentences,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=512
        )
        
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state
        
        return embeddings, inputs['attention_mask']
    
    def compute_bertscore(self, candidates, references, verbose=False):
        """
        Computes BERTScore.
        """
        if isinstance(candidates, str):
            candidates = [candidates]
        if isinstance(references, str):
            references = [references]
        
        assert len(candidates) == len(references), "Candidate and reference counts must be equal."
        
        precisions, recalls, f1s = [], [], []
        
        if not candidates or not references:
            return {'precision': [0.0], 'recall': [0.0], 'f1': [0.0]}

        for i in range(len(candidates)):
            candidate_text = candidates[i]
            reference_text = references[i]

            if not candidate_text.strip() or not reference_text.strip():
                precisions.append(0.0)
                recalls.append(0.0)
                f1s.append(0.0)
                continue

            cand_embeddings, cand_masks = self.get_embeddings([candidate_text])
            ref_embeddings, ref_masks = self.get_embeddings([reference_text])
            
            if not cand_masks[0].any() or not ref_masks[0].any():
                precisions.append(0.0)
                recalls.append(0.0)
                f1s.append(0.0)
                continue

            cand_emb = cand_embeddings[0][cand_masks[0].bool()]
            ref_emb = ref_embeddings[0][ref_masks[0].bool()]
            
            cand_emb_norm = F.normalize(cand_emb, p=2, dim=1)
            ref_emb_norm = F.normalize(ref_emb, p=2, dim=1)
            
            sim_matrix = torch.mm(cand_emb_norm, ref_emb_norm.transpose(0, 1))
            
            precision_scores = sim_matrix.max(dim=1)[0]
            precision = precision_scores.mean().item()
            
            recall_scores = sim_matrix.max(dim=0)[0]
            recall = recall_scores.mean().item()
            
            if precision + recall > 0:
                f1 = 2 * precision * recall / (precision + recall)
            else:
                f1 = 0.0
            
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)
            
            if verbose:
                print(f"  Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
        
        return {
            'precision': precisions,
            'recall': recalls,
            'f1': f1s
        }
    
    def score_single_pair(self, candidate: str, reference: str, verbose=False):
        """
        Computes BERTScore F1 for a single pair of sentences.
        """
        if not candidate.strip() or not reference.strip():
            return 0.0

        result = self.compute_bertscore([candidate], [reference], verbose=verbose)
        return result['f1'][0]

    def compute_cls_similarity(self, sentences1, sentences2):
        """
        Computes cosine similarity of [CLS] embeddings for two sentences.
        """
        if isinstance(sentences1, str):
            sentences1 = [sentences1]
        if isinstance(sentences2, str):
            sentences2 = [sentences2]
        
        assert len(sentences1) == len(sentences2), "Lengths of sentence lists must be equal."
        
        similarities = []
        for s1, s2 in zip(sentences1, sentences2):
            if not s1.strip() or not s2.strip():
                similarities.append(0.0)
                continue

            emb1, _ = self.get_embeddings([s1])
            cls_emb1 = emb1[:, 0, :]
            
            emb2, _ = self.get_embeddings([s2])
            cls_emb2 = emb2[:, 0, :]
            
            sim = F.cosine_similarity(cls_emb1, cls_emb2, dim=1)
            similarities.append(sim.item())
        
        return similarities

def calculate_bleu_similarity(candidate_text: str, reference_text: str) -> float:
    """
    Calculates BLEU similarity between two texts.
    """
    if not isinstance(candidate_text, str):
        candidate_text = str(candidate_text)
    if not isinstance(reference_text, str):
        reference_text = str(reference_text)

    candidate_tokens = nltk.word_tokenize(candidate_text.lower())
    reference_tokens = nltk.word_tokenize(reference_text.lower())

    references = [reference_tokens]
    hypothesis = candidate_tokens

    if not hypothesis or not references[0]:
        return 0.0

    weights = (0.25, 0.25, 0.25, 0.25)
    smooth = SmoothingFunction().method1
    bleu_score = sentence_bleu(references, hypothesis, weights=weights, smoothing_function=smooth)

    return bleu_score

def calculate_single_pair_similarity_metrics(candidate_text: str, reference_text: str, bert_scorer: LocalBERTScore):
    """
    Calculates BLEU, BERTScore F1, and CLS similarity between a candidate and a single reference text.
    """
    candidate_str = str(candidate_text) if not isinstance(candidate_text, str) else candidate_text
    ref_str = str(reference_text) if not isinstance(reference_text, str) else reference_text
    
    metrics = {}
    
    metrics['BLEU_similarity'] = round(calculate_bleu_similarity(candidate_str, ref_str), 4)
    metrics['BERTScore_F1_similarity'] = round(bert_scorer.score_single_pair(candidate_str, ref_str), 4)
    metrics['CLS_similarity'] = round(bert_scorer.compute_cls_similarity([candidate_str], [ref_str])[0], 4)
    
    return metrics

def main():
    # Configure BERT model path
    # Using a public Hugging Face model for demonstration
    bert_model_identifier = "bert-base-uncased" 
    
    try:
        bert_scorer = LocalBERTScore(bert_model_identifier)
    except Exception as e:
        print(f"Error initializing BERT model: {e}")
        return
    
    print("\n--- Similarity Metrics Demo ---")

    # Example 1: Similar sentences
    candidate_1 = "The patient has a mild fever and a cough."
    reference_1 = "A slight fever and some coughing are present in the patient."
    
    print(f"\nExample 1:")
    print(f"Candidate: \"{candidate_1}\"")
    print(f"Reference: \"{reference_1}\"")
    metrics_1 = calculate_single_pair_similarity_metrics(candidate_1, reference_1, bert_scorer)
    print(f"Metrics: {metrics_1}")


if __name__ == "__main__":
    main()
