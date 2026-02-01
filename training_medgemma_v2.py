import torch
import torch.nn as nn
import pytorch_lightning as pl
import torch
from itertools import chain
from peft import LoraConfig, get_peft_model
from typing import Any
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoConfig
from PIL import Image
import pandas as pd
from pathlib import Path
import math
from torch.utils.data import Dataset, DataLoader
import io
import os
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
from bert_score import BERTScorer
import torch.nn.functional as F


class CheXpertPlusDataset(Dataset):
    def __init__(self, csv_path, dataset_root, split, max_size=None):
        self.dataset_root = dataset_root
        # Load all data from CSV
        csv_df = pd.read_csv(csv_path)
        print("CSV: ", csv_df.keys())
        self.data = []
        print("Collecting data")
        count_added = 0
        for i, row in csv_df.iterrows():
            if row['split'] == split and row['section_findings'] != '' and row['section_findings'] is not None and (isinstance(row['section_findings'], str) or not math.isnan(row['section_findings'])):
                item_to_add = {
                    'image_path': Path(row['path_to_image']).with_suffix(".png"),
                    'text': row['section_findings']
                }
                self.data.append(item_to_add)
                count_added += 1
                if count_added == max_size:
                    break
        self.size = max_size if max_size else len(self.data)
        self._data_iter = self._create_data_generator()
    def _create_data_generator(self):
        """Create a generator that yields processed items one by one (single-process)."""
        for item in self.data:
            try:
                full_image_path = os.path.join(self.dataset_root, item['image_path'])
                with open(full_image_path, 'rb') as f:
                    image_data = f.read()
                
                result = {
                    'image': image_data,
                    'text': item['text'],
                    'image_path': full_image_path
                }
                
                yield result
            except Exception as e:
                print(f"Error processing {item['image_path']}: {e}")
                continue

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        while True:
            try:
                try:
                    item = next(self._data_iter)
                except StopIteration:
                    # Restart generator if exhausted (optional: only if needed for multiple epochs)
                    # raise StopIteration()
                    self._data_iter = self._create_data_generator()
                    item = next(self._data_iter)
                # Convert image bytes to PIL Image
                image = Image.open(io.BytesIO(item['image'])).convert("RGB")
                result = {
                    'image': image,
                    'ground_truth': item['text'],
                    'image_path': item['image_path']
                }
                # Explicit cleanup
                del item
                return result
            except:
                pass

    def __del__(self):
        if hasattr(self, '_use_multiprocessing') and self._use_multiprocessing:
            # Cleanup multiprocessing resources
            self.stop_event.set()
            for p in self.processes:
                p.join(timeout=3)  # Avoid hanging on join
            self.data_queue.close()
            self.data_queue.join_thread()  # Clean up thread


class BatchTreat:

    def __init__(self, processor, mode="train"):
        self.mode = mode
        self.processor = processor
    def collate_fn(self, examples: list[dict[str, Any]]):
        with torch.no_grad():
            
            texts = []
            images = []
            gts = []
            for example in examples:
                image = [example["image"]]
                gt = example["ground_truth"]
                gts.append(gt)
                image = image
                images.append(image)
                messages = [
                        {
                            "role": "system",
                            "content": [{"type": "text", "text": "Please succinctly describe the findings for the above chest x-ray."}]
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Describe this X-ray"},
                                {"type": "image"}
                            ] 
                        }]
                if self.mode == "train":
                    messages.append({
                            "role": "assistant",
                            "content": gt
                        })
                        
                texts.append(self.processor.apply_chat_template(
                    messages, add_generation_prompt=(self.mode=="valid"), tokenize=False
                ).strip())
            batch = self.processor(text=texts, images=images, return_tensors="pt",  padding=True, device="cpu")
            
            batch['pixel_values'] = batch['pixel_values'].to(dtype=torch.bfloat16)
            if self.mode == "train":
                labels = batch["input_ids"].clone()
                image_token_id = [
                    self.processor.tokenizer.convert_tokens_to_ids(
                        self.processor.tokenizer.special_tokens_map["boi_token"]
                    )
                ]
                labels[labels == self.processor.tokenizer.pad_token_id] = -100
                labels[labels == image_token_id] = -100
                labels[labels == 262144] = -100
                batch["labels"] = labels
            else:
                batch["labels"] = gts
            return batch


class BertScoreWrapper:

    def __init__(self, model='microsoft/deberta-large-mnli',
                  num_layers=None, batch_size=5, nthreads=1, device='cuda', gpu_mem_save=False):
        self.device = device
        self.tokenizer = PTBTokenizer()
        self.gpu_mem_save = gpu_mem_save
        self.evaluator = BERTScorer(
            model_type=model,
            num_layers=num_layers,
            nthreads=nthreads,
            batch_size=batch_size,
            device=device
        )
        if self.gpu_mem_save:
            self.evaluator._model.to('cpu')

    def compute_score(self, refs, cands, *args, **kwrags):
        refs = {idx: [{'caption':c}] for idx, c in enumerate(refs)}
        cands = {idx: [{'caption':c}] for idx, c in enumerate(cands)}
        refs, cands = self.tokenizer.tokenize(refs), self.tokenizer.tokenize(cands)
        cands = list(chain.from_iterable(cands.values()))
        refs = list(chain.from_iterable(refs.values()))
        _, _, f1 =  self.evaluator.score(cands, refs)
        return f1

class ImgPool(nn.Sequential):
    def __init__(self, num_chanels=256):
        super().__init__()
        self.pool = nn.Conv1d(num_chanels, 1, kernel_size=1, dtype=torch.float32)


class SelfRefLoss(nn.Module):
    def __init__(self, config, num_chanels=256, tau=2.0):
        super().__init__()
        self.img_pool = ImgPool(num_chanels).to(torch.device("cuda"))
        self.tau = tau
        self.config = config

    def return_aggr_weights(self, attns, labels, eps=1e-8):
        weights = torch.mean(attns[:,:,-1,:], dim=1)
        weights[labels==-100] = 0
        return weights / torch.sum(weights + eps)
    
    def compute_loss(self, labels, img_tokens, text_logits, attn_weights, emb_weights):
        weights = self.return_aggr_weights(attn_weights, labels)
        scale = self.config.text_config.hidden_size ** (0.5)
        text_aggr = torch.einsum("bsd, de -> bse", 
                                 F.gumbel_softmax(text_logits.float(), tau=self.tau, hard=False,
                                                   eps=1e-10, dim=-1), emb_weights.float()) * scale
        
        text_aggr = torch.sum(text_aggr * weights[:,:,None].float(), dim=1)
        img_aggr = self.img_pool(img_tokens.float())[:,0,:]
        sim = F.cosine_similarity(text_aggr, img_aggr)
        loss = torch.mean(torch.exp(-sim), dim=0)
        return self.img_pool.pool.weight, weights, sim, loss


# from loss_medgemma import collate_loss_fn
class MedgemmaModule(pl.LightningModule):
    def __init__(self, model, processor, config, alpha=0, generate=True, tau=2.0):
        super().__init__()
        self.model = model
        self.processor = processor
        self.alpha = alpha
        self.config=config
        self.generate = generate
        self.tau = tau
        self.scorer = BertScoreWrapper()
        self.ref_loss = SelfRefLoss(config, tau=self.tau)
        self.iter = 0
        
    def configure_optimizers(self):
        optimizer_grouped_parameters = [
            {
                "params": self.model.parameters(),
                "lr": 1e-4
            },
            {
                "params": self.ref_loss.parameters(), # <--- Добавляем параметры img_pool
                "lr": 1e-4  # Можно задать другой LR, если нужно, например 1e-3
            }
        ]
        return torch.optim.Adam(optimizer_grouped_parameters)
    
    def training_step(self, batch):
        outputs = self.model(**batch, output_attentions=True)
        loss = outputs["loss"]
        if self.alpha > 0:
            img_weights, weights, sim, self_ref_loss = self.ref_loss.compute_loss(batch["labels"], outputs["image_hidden_states"],
                                                        outputs["logits"], outputs["attentions"][-1],
                                                          self.model.get_input_embeddings().weight)
            loss = (1 - self.alpha) * loss + self.alpha * self_ref_loss
        #collate_loss_fn(outputs, batch["labels"])
        #self.train_loss.append(loss.detach())
        #print(loss)
        # if self.iter % 100 == 0:
        #     print(f"weights: {weights.reshape(-1).detach()}")
        #     print(f"imgs: {img_weights.reshape(-1).detach()}")
        #     print(f"weights: {weights.requires_grad}")
        self.iter = self.iter + 1
        return self._log_metrics(sim, loss, None, "train")

    def validation_step(self, batch):
        labels = batch["labels"]
        if self.generate:
            input_len = batch["input_ids"].shape[-1]
            generation = self.model.generate(**batch, max_new_tokens=200, do_sample=False)
            pred = generation[:, input_len:]
        else:
            outputs = self.model(**batch)
            pred = outputs["logits"].argmax(axis=-1)
            pred[labels==-100] = 262144
            labels[labels==-100] = 262144
        pred_text = []
        labels_text = []
        for i in range(pred.shape[0]):
            pred_text.append(self.processor.decode(pred[i], skip_special_tokens=True))
            if self.generate:
                labels_text=labels
            else:
                labels_text.append(self.processor.decode(labels[i], skip_special_tokens=True))
        score = self.scorer.compute_score(labels_text, pred_text)
        self._log_metrics(None, None, score, "valid")
        return {}
    
    def _log_metrics(self, sim, loss, score, kind):
        metrics = {}
        if sim is not None:
            metrics[f"{kind}_sim"] = sim.mean()
        if loss is not None:
            metrics[f"{kind}_loss"] = loss
        if score is not None:
            metrics[f"bert_score"] = score.mean()
        self.log_dict(
            metrics,
            prog_bar=True,
            logger=True,
            on_step=kind == "train",
            on_epoch=True,
        )
        return loss
   

def main(alpha, tau, dir="runs/check/"):
    model_id_medgemma = "google/medgemma-4b-it"
    dir = dir + f"alpha={alpha}, tau={tau}"
    config = AutoConfig.from_pretrained(model_id_medgemma)
    config.text_config.output_attentions = True
    #config.output_hidden_states = True
    model, processor = AutoModelForImageTextToText.from_pretrained(
        model_id_medgemma,
        config = config, 
        torch_dtype=torch.bfloat16,
        device_map="auto",
    ), AutoProcessor.from_pretrained(model_id_medgemma, use_fast=True)
    peft_config = LoraConfig(
            lora_alpha=16,
            lora_dropout=0.05,
            r=16,
            bias="none",
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
            modules_to_save=[
                "lm_head",
                "embed_tokens",
                "multi_modal_projector"
            ],
        )
    # Create the model
    gemma_model = MedgemmaModule(model, processor, config, alpha=alpha, tau=tau)
    
    # Wrap the model with LoRA
    gemma_model.model = get_peft_model(gemma_model.model, peft_config)

    csv_path = "/home/d.tokar/data/chexpertplus/df_chexpert_plus_240401.csv"
    dataset_root = "/home/d.tokar/data/chexpertplus/PNG/PNG"
    data = {
        "train" : CheXpertPlusDataset(csv_path, dataset_root, "train", max_size=5000),
        "validation" : CheXpertPlusDataset(csv_path, dataset_root, "valid", max_size=None)
    }
    valid_dataset = data["validation"]
    train_dataset = data["train"]

    btrain = BatchTreat(processor, mode="train")
    bvalid = BatchTreat(processor, mode="valid")

    valid_dataloader = DataLoader(valid_dataset, batch_size=5, shuffle=False, collate_fn=bvalid.collate_fn)
    train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=True, collate_fn=btrain.collate_fn)
    callbacks = [
            pl.callbacks.TQDMProgressBar(leave=True),
            pl.callbacks.LearningRateMonitor(),
        ]
    trainer = pl.Trainer(devices=1,accelerator="gpu", max_epochs=5, default_root_dir=dir, callbacks=callbacks)
    # Train the model ⚡
    trainer.fit(gemma_model, train_dataloader, valid_dataloader)

if __name__ == "__main__":
    dir = "runs/alpha_00"
    main(alpha=0.7, tau=2.0)