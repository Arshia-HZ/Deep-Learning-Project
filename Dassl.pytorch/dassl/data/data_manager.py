import torch
import torchvision.transforms as T
from tabulate import tabulate
from torch.utils.data import Dataset as TorchDataset
import clip
from dassl.utils import read_image
import json
import random
import numpy as np

from .datasets import build_dataset
from .samplers import build_sampler
from .transforms import INTERPOLATION_MODES, build_transform
from templates.imagenet_templates import IMAGENET_TEMPLATES
from templates.mapper_data import ctx_templates


def build_data_loader(
        cfg,
        sampler_type="SequentialSampler",
        data_source=None,
        batch_size=64,
        n_domain=0,
        n_ins=2,
        tfm=None,
        is_train=True,
        dataset_wrapper=None,
        class_names=None
):
    
    if is_train and cfg.TRAINER.NAME == "MaPLe":
        if cfg.TRAINER.MAPLE.USE_TEXT_SUPERVISION:
            
            dataset_wrapper = DatasetWrapper_MaPLeProText
        else:
            
            dataset_wrapper = DatasetWrapper

    
    sampler = build_sampler(
        sampler_type,
        cfg=cfg,
        data_source=data_source,
        batch_size=batch_size,
        n_domain=n_domain,
        n_ins=n_ins
    )

    if dataset_wrapper is None:
        dataset_wrapper = DatasetWrapper

    
    data_loader = torch.utils.data.DataLoader(
        dataset_wrapper(cfg, data_source, transform=tfm, is_train=is_train, class_names=class_names),
        batch_size=batch_size,
        sampler=sampler,
        num_workers=cfg.DATALOADER.NUM_WORKERS,
        drop_last=is_train and len(data_source) >= batch_size,
        pin_memory=(torch.cuda.is_available() and cfg.USE_CUDA)
    )
    
    assert len(data_loader) > 0
    return data_loader


class DataManager:

    def __init__(
            self,
            cfg,
            custom_tfm_train=None,
            custom_tfm_test=None,
            dataset_wrapper=None
    ):
        
        dataset = build_dataset(cfg)

        
        if custom_tfm_train is None:
            tfm_train = build_transform(cfg, is_train=True)
        else:
            print("* Using custom transform for training")
            tfm_train = custom_tfm_train

        if custom_tfm_test is None:
            tfm_test = build_transform(cfg, is_train=False)
        else:
            print("* Using custom transform for testing")
            tfm_test = custom_tfm_test

        
        train_loader_x = build_data_loader(
            cfg,
            sampler_type=cfg.DATALOADER.TRAIN_X.SAMPLER,
            data_source=dataset.train_x,
            batch_size=cfg.DATALOADER.TRAIN_X.BATCH_SIZE,
            n_domain=cfg.DATALOADER.TRAIN_X.N_DOMAIN,
            n_ins=cfg.DATALOADER.TRAIN_X.N_INS,
            tfm=tfm_train,
            is_train=True,
            dataset_wrapper=dataset_wrapper,
            class_names=dataset.classnames
        )

        
        train_loader_u = None
        if dataset.train_u:
            sampler_type_ = cfg.DATALOADER.TRAIN_U.SAMPLER
            batch_size_ = cfg.DATALOADER.TRAIN_U.BATCH_SIZE
            n_domain_ = cfg.DATALOADER.TRAIN_U.N_DOMAIN
            n_ins_ = cfg.DATALOADER.TRAIN_U.N_INS

            if cfg.DATALOADER.TRAIN_U.SAME_AS_X:
                sampler_type_ = cfg.DATALOADER.TRAIN_X.SAMPLER
                batch_size_ = cfg.DATALOADER.TRAIN_X.BATCH_SIZE
                n_domain_ = cfg.DATALOADER.TRAIN_X.N_DOMAIN
                n_ins_ = cfg.DATALOADER.TRAIN_X.N_INS

            train_loader_u = build_data_loader(
                cfg,
                sampler_type=sampler_type_,
                data_source=dataset.train_u,
                batch_size=batch_size_,
                n_domain=n_domain_,
                n_ins=n_ins_,
                tfm=tfm_train,
                is_train=True,
                dataset_wrapper=dataset_wrapper
            )

        
        val_loader = None
        if dataset.val:
            val_loader = build_data_loader(
                cfg,
                sampler_type=cfg.DATALOADER.TEST.SAMPLER,
                data_source=dataset.val,
                batch_size=cfg.DATALOADER.TEST.BATCH_SIZE,
                tfm=tfm_test,
                is_train=False,
                dataset_wrapper=dataset_wrapper
            )

        
        test_loader = build_data_loader(
            cfg,
            sampler_type=cfg.DATALOADER.TEST.SAMPLER,
            data_source=dataset.test,
            batch_size=cfg.DATALOADER.TEST.BATCH_SIZE,
            tfm=tfm_test,
            is_train=False,
            dataset_wrapper=dataset_wrapper
        )

        
        self._num_classes = dataset.num_classes
        self._num_source_domains = len(cfg.DATASET.SOURCE_DOMAINS)
        self._lab2cname = dataset.lab2cname

        
        self.dataset = dataset
        self.train_loader_x = train_loader_x
        self.train_loader_u = train_loader_u
        self.val_loader = val_loader
        self.test_loader = test_loader

        if cfg.VERBOSE:
            self.show_dataset_summary(cfg)

    @property
    def num_classes(self):
        return self._num_classes

    @property
    def num_source_domains(self):
        return self._num_source_domains

    @property
    def lab2cname(self):
        return self._lab2cname

    def show_dataset_summary(self, cfg):
        dataset_name = cfg.DATASET.NAME
        source_domains = cfg.DATASET.SOURCE_DOMAINS
        target_domains = cfg.DATASET.TARGET_DOMAINS

        table = []
        table.append(["Dataset", dataset_name])
        if source_domains:
            table.append(["Source", source_domains])
        if target_domains:
            table.append(["Target", target_domains])
        table.append(["# classes", f"{self.num_classes:,}"])
        table.append(["# train_x", f"{len(self.dataset.train_x):,}"])
        if self.dataset.train_u:
            table.append(["# train_u", f"{len(self.dataset.train_u):,}"])
        if self.dataset.val:
            table.append(["# val", f"{len(self.dataset.val):,}"])
        table.append(["# test", f"{len(self.dataset.test):,}"])

        print(tabulate(table))


class DatasetWrapper(TorchDataset):

    def __init__(self, cfg, data_source, transform=None, is_train=False, class_names=None):
        self.cfg = cfg
        self.data_source = data_source
        self.transform = transform  
        self.is_train = is_train
        self.class_names = class_names
        
        self.k_tfm = cfg.DATALOADER.K_TRANSFORMS if is_train else 1
        self.return_img0 = cfg.DATALOADER.RETURN_IMG0

        if self.k_tfm > 1 and transform is None:
            raise ValueError(
                "Cannot augment the image {} times "
                "because transform is None".format(self.k_tfm)
            )

        
        interp_mode = INTERPOLATION_MODES[cfg.INPUT.INTERPOLATION]
        to_tensor = []
        to_tensor += [T.Resize(cfg.INPUT.SIZE, interpolation=interp_mode)]
        to_tensor += [T.ToTensor()]
        if "normalize" in cfg.INPUT.TRANSFORMS:
            normalize = T.Normalize(
                mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD
            )
            to_tensor += [normalize]
        self.to_tensor = T.Compose(to_tensor)

    def __len__(self):
        return len(self.data_source)

    def __getitem__(self, idx):
        item = self.data_source[idx]

        output = {
            "label": item.label,
            "domain": item.domain,
            "impath": item.impath,
            "index": idx
        }

        img0 = read_image(item.impath)

        if self.transform is not None:
            if isinstance(self.transform, (list, tuple)):
                for i, tfm in enumerate(self.transform):
                    img = self._transform_image(tfm, img0)
                    keyname = "img"
                    if (i + 1) > 1:
                        keyname += str(i + 1)
                    output[keyname] = img
            else:
                img = self._transform_image(self.transform, img0)
                output["img"] = img
        else:
            output["img"] = img0

        if self.return_img0:
            output["img0"] = self.to_tensor(img0)  

        return output

    def _transform_image(self, tfm, img0):
        img_list = []

        for k in range(self.k_tfm):
            img_list.append(tfm(img0))

        img = img_list
        if len(img) == 1:
            img = img[0]

        return img


class DatasetWrapper_MaPLeProText(DatasetWrapper):
    """
    Enhanced dataset wrapper for MaPLe-ProText hybrid approach
    Combines standard image data with text supervision signals
    """

    def __init__(self, cfg, data_source, transform=None, is_train=False, class_names=None):
        super().__init__(cfg, data_source, transform, is_train, class_names)
        
        self.cfg = cfg
        self.class_names = class_names
        self.use_text_supervision = is_train and cfg.TRAINER.MAPLE.USE_TEXT_SUPERVISION
        
        if self.use_text_supervision:
            self._initialize_text_supervision()
        
        
        self.text_dropout_prob = cfg.TRAINER.MAPLE.TEXT_DROPOUT_PROB if hasattr(cfg.TRAINER.MAPLE, 'TEXT_DROPOUT_PROB') else 0.1
        self.text_sampling_strategy = cfg.TRAINER.MAPLE.TEXT_SAMPLING_STRATEGY if hasattr(cfg.TRAINER.MAPLE, 'TEXT_SAMPLING_STRATEGY') else "random"

    def _initialize_text_supervision(self):
        """Initialize text supervision data based on configuration"""
        self.supervision_texts = {}
        self.supervision_labels = {}
        
        
        name_to_id = {}
        for idx, class_name in enumerate(self.class_names):
            name_to_id[class_name.lower().replace("_", " ")] = idx
        
        
        for idx, class_name in enumerate(self.class_names):
            self.supervision_texts[idx] = []
            self.supervision_labels[idx] = []

        
        if self.cfg.TRAINER.MAPLE.USE_TEMPLATES:
            self._load_template_supervision(name_to_id)
        
        
        if self.cfg.TRAINER.MAPLE.USE_ATTRIBUTE_DATA:
            self._load_attribute_supervision(name_to_id)
        
        
        if hasattr(self.cfg.TRAINER.MAPLE, 'TEMPLATE_PATH') and self.cfg.TRAINER.MAPLE.TEMPLATE_PATH != "":
            self._load_gpt_supervision(name_to_id)
        
        
        if self.cfg.TRAINER.MAPLE.USE_DESCRIPTIONS and hasattr(self.cfg.TRAINER.MAPLE, 'DESCRIPTION_PATH'):
            self._load_description_supervision(name_to_id)
        
        print(f"Text supervision initialized with {sum(len(texts) for texts in self.supervision_texts.values())} total supervision texts")

    def _load_template_supervision(self, name_to_id):
        """Load ImageNet template-based supervision"""
        print("Loading template-based text supervision")
        n_templates_per_class = self.cfg.TRAINER.MAPLE.N_TEMPLATES_PER_CLASS if hasattr(self.cfg.TRAINER.MAPLE, 'N_TEMPLATES_PER_CLASS') else 5
        
        for idx, class_name in enumerate(self.class_names):
            class_name_formatted = class_name.replace("_", " ")
            
            
            if n_templates_per_class >= len(IMAGENET_TEMPLATES):
                selected_templates = IMAGENET_TEMPLATES
            else:
                selected_templates = random.sample(IMAGENET_TEMPLATES, n_templates_per_class)
            
            supervision_texts = [t.format(class_name_formatted) for t in selected_templates]
            self.supervision_texts[idx].extend(supervision_texts)
            self.supervision_labels[idx].extend([idx] * len(supervision_texts))

    def _load_attribute_supervision(self, name_to_id):
        """Load attribute-based supervision"""
        print("Loading attribute-based text supervision")
        
        for idx, class_name in enumerate(self.class_names):
            class_name_formatted = class_name.replace("_", " ")
            supervision_texts = [t.format(class_name_formatted) for t in ctx_templates]
            self.supervision_texts[idx].extend(supervision_texts)
            self.supervision_labels[idx].extend([idx] * len(supervision_texts))

    def _load_gpt_supervision(self, name_to_id):
        """Load GPT-generated supervision texts"""
        print(f"Loading GPT-generated text supervision from {self.cfg.TRAINER.MAPLE.TEMPLATE_PATH}")
        
        try:
            with open(self.cfg.TRAINER.MAPLE.TEMPLATE_PATH, "r") as f:
                gpt_prompts = json.load(f)
            
            classes_found = 0
            for class_key, prompt_list in gpt_prompts.items():
                class_key_formatted = class_key.replace("_", " ").lower()
                
                if class_key_formatted in name_to_id:
                    class_idx = name_to_id[class_key_formatted]
                    self.supervision_texts[class_idx].extend(prompt_list)
                    self.supervision_labels[class_idx].extend([class_idx] * len(prompt_list))
                    classes_found += 1
            
            print(f"Found GPT supervision for {classes_found} classes")
            
        except FileNotFoundError:
            print(f"Warning: GPT template file not found at {self.cfg.TRAINER.MAPLE.TEMPLATE_PATH}")

    def _load_description_supervision(self, name_to_id):
        """Load description-based supervision"""
        print(f"Loading description-based text supervision from {self.cfg.TRAINER.MAPLE.DESCRIPTION_PATH}")
        
        try:
            with open(self.cfg.TRAINER.MAPLE.DESCRIPTION_PATH, "r") as f:
                descriptions = json.load(f)
            
            for class_name, desc_list in descriptions.items():
                class_name_formatted = class_name.lower().replace("_", " ")
                
                if class_name_formatted in name_to_id:
                    class_idx = name_to_id[class_name_formatted]
                    self.supervision_texts[class_idx].extend(desc_list)
                    self.supervision_labels[class_idx].extend([class_idx] * len(desc_list))
                    
        except FileNotFoundError:
            print(f"Warning: Description file not found at {self.cfg.TRAINER.MAPLE.DESCRIPTION_PATH}")

    def _get_supervision_text(self, class_idx):
        """Get supervision text for a given class"""
        if not self.use_text_supervision or class_idx not in self.supervision_texts:
            return None, None
        
        supervision_list = self.supervision_texts[class_idx]
        
        if len(supervision_list) == 0:
            return None, None
        
        
        if self.text_sampling_strategy == "random":
            selected_text = random.choice(supervision_list)
        elif self.text_sampling_strategy == "sequential":
            
            selected_text = supervision_list[hash(class_idx) % len(supervision_list)]
        else:  
            selected_text = random.choice(supervision_list)
        
        return selected_text, class_idx

    def __getitem__(self, idx):
        
        output = super().__getitem__(idx)
        
        
        if self.use_text_supervision:
            class_idx = output["label"]
            supervision_text, text_label = self._get_supervision_text(class_idx)
            
            if supervision_text is not None:
                
                supervision_tokens = clip.tokenize([supervision_text], truncate=True, context_length=77)
                output["supervision_texts"] = supervision_tokens.squeeze(0)
                output["text_labels"] = torch.tensor(text_label)
            else:
                
                output["supervision_texts"] = None
                output["text_labels"] = None
        
        return output


class DatasetWrapper_TextOnly(TorchDataset):
    """
    Text-only dataset wrapper (preserved from original ProText implementation)
    """

    def __init__(self, cfg, class_names):
        self.cfg = cfg
        self.class_names = class_names
        name_to_id = {}
        for idd, class_name in enumerate(self.class_names):
            name_to_id[class_name.lower().replace("_", " ")] = idd
        
        
        self.text_input_list = []
        self.text_label_list = []
        self.one_hot_labels = []
        nctx_learnable = cfg.TRAINER.PROTEXT.N_CTX_TEXT
        
        if cfg.TRAINER.PROTEXT.USE_TEMPLATES:
            print(f"Using standard 80 templates for data creation")
            
            for idx, class_name in enumerate(self.class_names):
                
                input_text = [t.format(class_name.replace("_", " ")) for t in IMAGENET_TEMPLATES]
                
                if nctx_learnable <= 4:  
                    label_text = [input_text[0]] * (len(input_text) - 1)  
                else:
                    
                    prompt_prefix = " ".join(["X"] * nctx_learnable)
                    label_text = [prompt_prefix + " " + class_name.replace("_", " ") + "."] * (len(input_text) - 1)
                input_text = input_text[1::]  
                labels = [name_to_id[class_name.lower().replace("_", " ")]] * (len(input_text))
                self.text_input_list += input_text
                self.text_label_list += label_text
                self.one_hot_labels += labels
                
        if cfg.TRAINER.PROTEXT.USE_ATTRIBUTE_DATA:
            print(f"Using 46 attribute prompt templates for data creation")
            for idx, class_name in enumerate(self.class_names):
                input_text = [t.format(class_name.replace("_", " ")) for t in ctx_templates]
                
                if nctx_learnable <= 4:  
                    label_text = [input_text[0]] * (len(input_text) - 1)  
                else:
                    
                    prompt_prefix = " ".join(["X"] * nctx_learnable)
                    label_text = [prompt_prefix + " " + class_name.replace("_", " ") + "."] * (len(input_text) - 1)
                input_text = input_text[1::]  
                labels = [name_to_id[class_name.lower().replace("_", " ")]] * (len(input_text))
                self.text_input_list += input_text
                self.text_label_list += label_text
                self.one_hot_labels += labels
        
        
        if cfg.TRAINER.PROTEXT.GPT_PATH != "":
            file = open(cfg.TRAINER.PROTEXT.GPT_PATH, "r")
            GPT_prompt_dict = json.load(file)
            k = 0
            for id, single_key in enumerate(GPT_prompt_dict.keys()):
                single_key_formatted = single_key.replace("_", " ").lower()
                temp_input_text = GPT_prompt_dict[single_key]
                
                if nctx_learnable <= 4:  
                    temp_label_text = ["a photo of a {}.".format(single_key_formatted)] * len(temp_input_text)  
                else:
                    
                    prompt_prefix = " ".join(["X"] * nctx_learnable)
                    temp_label_text = [prompt_prefix + " " + single_key + "."] * (len(temp_input_text))
                if single_key_formatted in name_to_id:
                    temp_labels = [name_to_id[single_key_formatted]] * len(temp_input_text)
                    self.text_input_list += temp_input_text
                    self.text_label_list += temp_label_text
                    self.one_hot_labels += temp_labels
                    k += 1

            print(f"Total classes used from GPT CUPL dataset are {k}")
        
        assert len(self.text_input_list) == len(self.one_hot_labels) == len(self.text_label_list)
        print(f"Total number of text samples in the dataset are {len(self.text_input_list)}")
        self.data_source = self.text_input_list

    def __len__(self):
        return len(self.text_input_list)

    def __getitem__(self, idx):
        single_input_label = clip.tokenize(self.text_input_list[idx])
        single_input_text = clip.tokenize(self.text_label_list[idx])
        label = self.one_hot_labels[idx]
        
        output = {"input_text": single_input_text, "output_text": single_input_label, "label": label}
        return output