import os.path as osp
from collections import OrderedDict
import math
import copy
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.cuda.amp import GradScaler, autocast

from dassl.engine import TRAINER_REGISTRY, TrainerX
from dassl.metrics import compute_accuracy
from dassl.utils import load_pretrained_weights, load_checkpoint
from dassl.optim import build_optimizer, build_lr_scheduler

from clip import clip
from clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

_tokenizer = _Tokenizer()


def load_clip_to_cpu(cfg):
    backbone_name = cfg.MODEL.BACKBONE.NAME
    url = clip._MODELS[backbone_name]
    model_path = clip._download(url)

    try:
        # loading JIT archive
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None

    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")
    design_details = {"trainer": 'MaPLe',
                      "vision_depth": 0,
                      "language_depth": 0, "vision_ctx": 0,
                      "language_ctx": 0,
                      "maple_length": cfg.TRAINER.MAPLE.N_CTX}
    model = clip.build_model(state_dict or model.state_dict(), design_details)

    return model


class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts, compound_prompts_deeper_text):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2) 
        combined = [x, compound_prompts_deeper_text, 0]
        outputs = self.transformer(combined)
        x = outputs[0]
        x = x.permute(1, 0, 2)
        x = self.ln_final(x).type(self.dtype)

        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x


class MultiModalPromptLearner(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = cfg.TRAINER.MAPLE.N_CTX
        ctx_init = cfg.TRAINER.MAPLE.CTX_INIT
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]
        clip_imsize = clip_model.visual.input_resolution
        cfg_imsize = cfg.INPUT.SIZE[0]
        
        assert cfg.TRAINER.MAPLE.PROMPT_DEPTH >= 1, "For MaPLe, PROMPT_DEPTH should be >= 1"
        self.compound_prompts_depth = cfg.TRAINER.MAPLE.PROMPT_DEPTH  
        assert cfg_imsize == clip_imsize, f"cfg_imsize ({cfg_imsize}) must equal to clip_imsize ({clip_imsize})"

        if ctx_init and (n_ctx) <= 4:
            
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = n_ctx
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)
        print('MaPLe design: Multi-modal Prompt Learning')
        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of MaPLe context words (tokens): {n_ctx}")
        
        
        self.proj = nn.Linear(ctx_dim, 768)
        self.proj.half()
        self.ctx = nn.Parameter(ctx_vectors)
        
        

        
        
        self.compound_prompts_text = nn.ParameterList([nn.Parameter(torch.empty(n_ctx, 512))
                                                    for _ in range(self.compound_prompts_depth - 1)])
        for single_para in self.compound_prompts_text:
            nn.init.normal_(single_para, std=0.02)
        
        single_layer = nn.Linear(ctx_dim, 768)
        self.compound_prompt_projections = _get_clones(single_layer, self.compound_prompts_depth - 1)

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])  
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        
        
        
        self.register_buffer("token_prefix", embedding[:, :1, :])  
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])  

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  
        self.name_lens = name_lens

    def construct_prompts(self, ctx, prefix, suffix, label=None):
        
        
        
        

        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]

        prompts = torch.cat(
            [
                prefix,  
                ctx,  
                suffix,  
            ],
            dim=1,
        )

        return prompts

    def forward(self):
        ctx = self.ctx

        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix
        prompts = self.construct_prompts(ctx, prefix, suffix)

        
        
        visual_deep_prompts = []
        for index, layer in enumerate(self.compound_prompt_projections):
            visual_deep_prompts.append(layer(self.compound_prompts_text[index]))
        
        
        return prompts, self.proj(self.ctx), self.compound_prompts_text, visual_deep_prompts   


class TextSupervisionEncoder(nn.Module):
    """Additional text encoder for ProText-style supervision"""
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.token_embedding = clip_model.token_embedding
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype
        
    def forward(self, text_tokens):
        """Forward pass for supervision texts (without prompts)"""
        
        if text_tokens.shape[1] != 77:
            
            if text_tokens.shape[1] < 77:
                padding = torch.zeros(text_tokens.shape[0], 77 - text_tokens.shape[1], 
                                    dtype=text_tokens.dtype, device=text_tokens.device)
                text_tokens = torch.cat([text_tokens, padding], dim=1)
            else:
                text_tokens = text_tokens[:, :77]
        
        x = self.token_embedding(text_tokens).type(self.dtype)
        x = x + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  

        
        
        compound_prompts_deeper = []  
        counter = torch.tensor(0)     
        
        
        transformer_input = [x, compound_prompts_deeper, counter]
        transformer_output = self.transformer(transformer_input)
        
        
        x = transformer_output[0] if isinstance(transformer_output, list) else transformer_output
        
        x = x.permute(1, 0, 2)  
        x = self.ln_final(x).type(self.dtype)
        
        
        x = x[torch.arange(x.shape[0]), text_tokens.argmax(dim=-1)] @ self.text_projection
        return x



class CustomCLIP(nn.Module):
    def __init__(self, cfg, classnames, clip_model):
        super().__init__()
        self.prompt_learner = MultiModalPromptLearner(cfg, classnames, clip_model)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.text_supervision_encoder = TextSupervisionEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
        self.dtype = clip_model.dtype
        
        
        self.text_supervision_weight = cfg.TRAINER.MAPLE.TEXT_SUPERVISION_WEIGHT if hasattr(cfg.TRAINER.MAPLE, 'TEXT_SUPERVISION_WEIGHT') else 0.5
        self.temperature = cfg.TRAINER.MAPLE.TEMPERATURE if hasattr(cfg.TRAINER.MAPLE, 'TEMPERATURE') else 0.07

    def encode_supervision_texts(self, supervision_texts):
        return self.text_supervision_encoder(supervision_texts)

    def compute_text_supervision_loss(self, prompted_text_features, supervision_text_features, text_labels=None):
        if prompted_text_features.shape[0] != supervision_text_features.shape[0]:
            if text_labels is not None:
                
                unique_labels, inverse_indices = torch.unique(text_labels, return_inverse=True)
                batch_prompted_features = prompted_text_features[unique_labels]  
                
                
                supervision_to_prompted_mapping = inverse_indices  
                aligned_prompted_features = batch_prompted_features[supervision_to_prompted_mapping]  
                
                prompted_text_features = aligned_prompted_features
            else:
                
                min_size = min(prompted_text_features.shape[0], supervision_text_features.shape[0])
                prompted_text_features = prompted_text_features[:min_size]
                supervision_text_features = supervision_text_features[:min_size]
        
        
        prompted_text_features = prompted_text_features / prompted_text_features.norm(dim=-1, keepdim=True)
        supervision_text_features = supervision_text_features / supervision_text_features.norm(dim=-1, keepdim=True)
        
        
        similarity_matrix = prompted_text_features @ supervision_text_features.t() / self.temperature
        
        if text_labels is not None and similarity_matrix.shape[0] == text_labels.shape[0]:
            
            targets = torch.arange(similarity_matrix.shape[0], device=similarity_matrix.device)
            return F.cross_entropy(similarity_matrix, targets)
        else:
            
            batch_size = min(similarity_matrix.shape[0], similarity_matrix.shape[1])
            similarity_matrix = similarity_matrix[:batch_size, :batch_size]
            labels = torch.arange(batch_size, device=similarity_matrix.device)
            
            
            loss_t2s = F.cross_entropy(similarity_matrix, labels)  
            loss_s2t = F.cross_entropy(similarity_matrix.t(), labels)  
            
            return (loss_t2s + loss_s2t) / 2

    def forward(self, image, label=None, supervision_texts=None, text_labels=None):
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()

        prompts, shared_ctx, deep_compound_prompts_text, deep_compound_prompts_vision = self.prompt_learner()
        
        
        text_features = self.text_encoder(prompts, tokenized_prompts, deep_compound_prompts_text)
        image_features = self.image_encoder(image.type(self.dtype), shared_ctx, deep_compound_prompts_vision)

        
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        
        logits = logit_scale * image_features @ text_features.t()
        main_loss = F.cross_entropy(logits, label) if self.training else logits

        
        if supervision_texts is not None and self.training:
            
            supervision_text_features = self.encode_supervision_texts(supervision_texts)
            
            
            text_supervision_loss = self.compute_text_supervision_loss(
                text_features, supervision_text_features, text_labels
            )
            
            
            total_loss = main_loss + self.text_supervision_weight * text_supervision_loss
            
            return {
                'total_loss': total_loss,
                'main_loss': main_loss,
                'text_supervision_loss': text_supervision_loss
            }
        
        return main_loss if self.training else logits


def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

class MIP(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.MAPLE.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)

        if cfg.TRAINER.MAPLE.PREC == "fp32" or cfg.TRAINER.MAPLE.PREC == "amp":
            # CLIP's default precision is fp16
            clip_model.float()

        print("Building custom CLIP")
        self.model = CustomCLIP(cfg, classnames, clip_model)

        if cfg.TRAINER.MAPLE.INIT:
            print(f"Loading ProText initialization from {cfg.TRAINER.MAPLE.INIT_PROTEXT}")
            ckpt = torch.load(cfg.TRAINER.MAPLE.INIT_PROTEXT, map_location="cpu", weights_only=False)
            state_dict = ckpt["state_dict"]

            if "prompt_learner.ctx" in state_dict:
                src_ctx = state_dict["prompt_learner.ctx"]
                dst_ctx = self.model.prompt_learner.ctx   

                with torch.no_grad():
                    if src_ctx.shape == dst_ctx.shape:
                        dst_ctx.copy_(src_ctx)
                        print(f"Loaded ProText ctx with shape {src_ctx.shape}")
                    else:
                        min_len = min(src_ctx.shape[0], dst_ctx.shape[0])
                        dst_ctx[:min_len].copy_(src_ctx[:min_len])
                        print(f"Partially loaded ProText ctx: {src_ctx.shape} → {dst_ctx.shape}")
            else:
                print("ProText ctx not found in checkpoint, skipping...")


        print("Turning off gradients in both the image and the text encoder")
        name_to_update = "prompt_learner"

        for name, param in self.model.named_parameters():
            if name_to_update not in name:
                # Make sure that VPT prompts are updated
                if "VPT" in name:
                    param.requires_grad_(True)
                else:
                    param.requires_grad_(False)

        # Double check
        enabled = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                enabled.add(name)
        print(f"Parameters to be updated: {enabled}")

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        # NOTE: only give prompt_learner to the optimizer
        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("MultiModalPromptLearner", self.model, self.optim, self.sched)

        self.scaler = GradScaler() if cfg.TRAINER.MAPLE.PREC == "amp" else None

        # Note that multi-gpu training could be slow because CLIP's size is
        # big, which slows down the copy operation in DataParallel
        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)

        model = self.model
        optim = self.optim
        scaler = self.scaler

        prec = self.cfg.TRAINER.MAPLE.PREC
        if prec == "amp":
            with autocast():
                loss = model(image, label)
            optim.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
        else:
            loss = model(image, label)
            optim.zero_grad()
            loss.backward()
            optim.step()

        loss_summary = {"loss": loss.item()}

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return loss_summary

    def parse_batch_train(self, batch):
        input = batch["img"]
        label = batch["label"]
        input = input.to(self.device)
        label = label.to(self.device)
        return input, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()

        # By default, the best model is loaded
        model_file = "model-best.pth.tar"

        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)

        for name in names:
            model_path = osp.join(directory, name, model_file)

            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]

            # Ignore fixed token vectors
            if "prompt_learner.token_prefix" in state_dict:
                del state_dict["prompt_learner.token_prefix"]

            if "prompt_learner.token_suffix" in state_dict:
                del state_dict["prompt_learner.token_suffix"]

            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            # set strict=False
            self._models[name].load_state_dict(state_dict, strict=False)

@TRAINER_REGISTRY.register()
class MaPLe(TrainerX):
    def check_cfg(self, cfg):
        assert cfg.TRAINER.MAPLE.PREC in ["fp16", "fp32", "amp"]

    def build_model(self):
        cfg = self.cfg
        classnames = self.dm.dataset.classnames

        print(f"Loading CLIP (backbone: {cfg.MODEL.BACKBONE.NAME})")
        clip_model = load_clip_to_cpu(cfg)

        if cfg.TRAINER.MAPLE.PREC == "fp32" or cfg.TRAINER.MAPLE.PREC == "amp":
            
            clip_model.float()

        print("Building custom CLIP with text supervision")
        self.model = CustomCLIP(cfg, classnames, clip_model)

        print("Turning off gradients in both the image and the text encoder")
        name_to_update = "prompt_learner"

        for name, param in self.model.named_parameters():
            if name_to_update not in name:
                
                if "VPT" in name:
                    param.requires_grad_(True)
                else:
                    param.requires_grad_(False)

        
        enabled = set()
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                enabled.add(name)
        print(f"Parameters to be updated: {enabled}")

        if cfg.MODEL.INIT_WEIGHTS:
            load_pretrained_weights(self.model, cfg.MODEL.INIT_WEIGHTS)

        self.model.to(self.device)
        
        self.optim = build_optimizer(self.model, cfg.OPTIM)
        self.sched = build_lr_scheduler(self.optim, cfg.OPTIM)
        self.register_model("MultiModalPromptLearner", self.model, self.optim, self.sched)

        self.scaler = GradScaler() if cfg.TRAINER.MAPLE.PREC == "amp" else None

        
        
        device_count = torch.cuda.device_count()
        if device_count > 1:
            print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
            self.model = nn.DataParallel(self.model)

    def forward_backward(self, batch):
        image, label = self.parse_batch_train(batch)
        
        
        supervision_texts = batch.get("supervision_texts", None)
        text_labels = batch.get("text_labels", None)
        
        if supervision_texts is not None:
            supervision_texts = supervision_texts.to(self.device)
        if text_labels is not None:
            text_labels = text_labels.to(self.device)

        model = self.model
        optim = self.optim
        scaler = self.scaler

        prec = self.cfg.TRAINER.MAPLE.PREC
        if prec == "amp":
            with autocast():
                output = model(image, label, supervision_texts, text_labels)
            optim.zero_grad()
            
            if isinstance(output, dict):
                loss = output['total_loss']
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
                
                loss_summary = {
                    "total_loss": output['total_loss'].item(),
                    "main_loss": output['main_loss'].item(),
                    "text_supervision_loss": output['text_supervision_loss'].item()
                }
            else:
                loss = output
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
                loss_summary = {"loss": loss.item()}
        else:
            output = model(image, label, supervision_texts, text_labels)
            optim.zero_grad()
            
            if isinstance(output, dict):
                loss = output['total_loss']
                loss.backward()
                optim.step()
                
                loss_summary = {
                    "total_loss": output['total_loss'].item(),
                    "main_loss": output['main_loss'].item(),
                    "text_supervision_loss": output['text_supervision_loss'].item()
                }
            else:
                loss = output
                loss.backward()
                optim.step()
                loss_summary = {"loss": loss.item()}

        if (self.batch_idx + 1) == self.num_batches:
            self.update_lr()

        return loss_summary

    def parse_batch_train(self, batch):
        input = batch["img"]
        label = batch["label"]
        input = input.to(self.device)
        label = label.to(self.device)
        return input, label

    def load_model(self, directory, epoch=None):
        if not directory:
            print("Note that load_model() is skipped as no pretrained model is given")
            return

        names = self.get_model_names()

        
        model_file = "model-best.pth.tar"

        if epoch is not None:
            model_file = "model.pth.tar-" + str(epoch)

        for name in names:
            model_path = osp.join(directory, name, model_file)

            if not osp.exists(model_path):
                raise FileNotFoundError('Model not found at "{}"'.format(model_path))

            checkpoint = load_checkpoint(model_path)
            state_dict = checkpoint["state_dict"]
            epoch = checkpoint["epoch"]

            
            if "prompt_learner.token_prefix" in state_dict:
                del state_dict["prompt_learner.token_prefix"]

            if "prompt_learner.token_suffix" in state_dict:
                del state_dict["prompt_learner.token_suffix"]

            print("Loading weights to {} " 'from "{}" (epoch = {})'.format(name, model_path, epoch))
            
            self._models[name].load_state_dict(state_dict, strict=False)