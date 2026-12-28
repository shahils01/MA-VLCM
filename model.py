"""SmolVLM image-language features + framewise GAT + temporal value regression."""

from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial

import torch
from torch import nn

from gat import GraphAttentionEncoder


# What each critic sees. vlm: frozen SmolVLM features of image + instruction;
# cnn: a small CNN trained on the same images; state: robot states through the graph encoder.
CRITIC_INPUTS = {
    "vlm_state": ("vlm", "state"),      # the original critic
    "state_only": ("state",),
    "cnn_state": ("cnn", "state"),
    "vlm_only": ("vlm",),
    "cnn_only": ("cnn",),
}


@dataclass
class ModelConfig:
    model_id: str = "HuggingFaceTB/SmolVLM-500M-Instruct"
    model_revision: str = "main"
    backbone_mode: str = "frozen"  # frozen | lora | full
    vl_dtype: str = "bfloat16"
    vl_hidden_dim: int = 960
    vl_batch_size: int = 4
    image_size: int = 512
    robot_obs_dim: int = 10
    clip_len: int = 6
    d_model: int = 128
    gnn_layers: int = 1
    attention_heads: int = 4
    temporal_layers: int = 1
    dropout: float = 0.2
    lora_rank: int = 8
    # Empty task_names preserves the original single-task checkpoint format.
    task_names: tuple = ()
    value_head_mode: str = "shared"  # shared | task
    formation_context: bool = False
    # value: one scalar per task/shared (legacy). outcome_time: shared competing-risks
    # hazard heads whose contract value is analytic; no task-specific outputs.
    head_type: str = "value"
    time_bin_edges: tuple = ()
    num_outcomes: int = 0
    progress_head: bool = False
    reward_contract: dict = None
    critic_inputs: str = "vlm_state"
    # The instruction text tells the VLM which task it is looking at. Critics without the
    # VLM get the task as a learned label instead; empty = no label.
    task_label_names: tuple = ()

    @property
    def parts(self):
        return CRITIC_INPUTS[self.critic_inputs]


def smolvlm_inputs(processor, images, prompts, dtype=None):
    """CPU-only chat template, image resize/tiling and normalization for one batch.
    dtype casts pixels to the model dtype early (and the pixel mask to bool), cutting
    the worker-to-GPU transfer ~3x; encode_inputs would cast them identically anyway."""
    texts = [processor.apply_chat_template([
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}
    ], add_generation_prompt=True) for prompt in prompts]
    # A nested image list denotes one image per example, rather than a multi-image example.
    inputs = dict(processor(text=texts, images=[[image] for image in images],
                            padding=True, return_tensors="pt"))
    if dtype is not None:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
        if "pixel_attention_mask" in inputs:
            inputs["pixel_attention_mask"] = inputs["pixel_attention_mask"].bool()
    return inputs


class SmolVLMBackbone(nn.Module):
    """Encode each image with its instruction; skip generation and vocabulary logits."""

    def __init__(self, cfg, device):
        super().__init__()
        from transformers import AutoProcessor, Idefics3Model

        self.cfg = cfg
        dtype = getattr(torch, cfg.vl_dtype) if device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(
            cfg.model_id, revision=cfg.model_revision, size={"longest_edge": cfg.image_size}
        )
        self.model = Idefics3Model.from_pretrained(
            cfg.model_id, revision=cfg.model_revision, torch_dtype=dtype,
            attn_implementation="sdpa",
        ).to(device)
        self.hidden_size = self.model.config.text_config.hidden_size
        self.frozen = cfg.backbone_mode == "frozen"
        self.model.requires_grad_(cfg.backbone_mode == "full")
        if cfg.backbone_mode == "lora":
            from peft import LoraConfig, get_peft_model

            self.model = get_peft_model(self.model, LoraConfig(
                r=cfg.lora_rank, lora_alpha=2 * cfg.lora_rank, lora_dropout=0.05,
                target_modules=r"text_model\..*\.(q_proj|v_proj)$",
            ))
        if not self.frozen:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.train(not self.frozen)

    def train(self, mode=True):
        return super().train(mode and not self.frozen)

    @property
    def cpu_preprocessor(self):
        """Picklable CPU-side preprocessing, so DataLoader workers can run it."""
        return partial(smolvlm_inputs, self.processor, dtype=next(self.model.parameters()).dtype)

    def encode_inputs(self, inputs):
        """GPU part: move processed inputs to the model and pool the last real token."""
        device = next(self.model.parameters()).device
        dtype = next(self.model.parameters()).dtype
        inputs = {
            key: value.to(device=device, dtype=dtype if value.is_floating_point() else value.dtype,
                          non_blocking=True)
            for key, value in inputs.items()
        }
        with torch.no_grad() if self.frozen else nullcontext():
            output = self.model(**inputs, use_cache=False, return_dict=True)
            # The final non-padding token attends to the image and all instruction tokens.
            positions = torch.arange(inputs["input_ids"].shape[1], device=device)
            last = (inputs["attention_mask"] * positions).amax(-1)
            pooled = output.last_hidden_state[torch.arange(len(last), device=device), last]
        return pooled.float()

    def forward(self, images, prompts):
        step = self.cfg.vl_batch_size
        return torch.cat([
            self.encode_inputs(smolvlm_inputs(self.processor, images[start:start + step],
                                              prompts[start:start + step]))
            for start in range(0, len(images), step)
        ])


class SmallCNN(nn.Module):
    """About 0.4M trainable weights: 96x96 RGB -> 6x6 grid -> one vector per image.
    The grid is flattened, not averaged, so robot and goal positions are kept."""

    def __init__(self, width):
        super().__init__()
        layers, channels = [], 3
        for out in (16, 32, 64, 64):
            layers += [nn.Conv2d(channels, out, 3, stride=2, padding=1), nn.GroupNorm(8, out), nn.GELU()]
            channels = out
        self.net = nn.Sequential(*layers, nn.Flatten(), nn.Linear(64 * 6 * 6, width))

    def forward(self, pixels):
        """uint8 images [batch, time, 3, 96, 96] -> [batch, time, width]"""
        b, t = pixels.shape[:2]
        images = pixels.flatten(0, 1).float() / 127.5 - 1.0
        return self.net(images).reshape(b, t, -1)


class MultimodalValueModel(nn.Module):
    def __init__(self, cfg, device=torch.device("cpu"), load_backbone=True):
        super().__init__()
        self.cfg = cfg
        self.backbone = SmolVLMBackbone(cfg, device) if load_backbone else None
        self.register_buffer("obs_mean", torch.zeros(cfg.robot_obs_dim))
        self.register_buffer("obs_std", torch.ones(cfg.robot_obs_dim))
        self.register_buffer("target_mean", torch.tensor(0.0))
        self.register_buffer("target_std", torch.tensor(1.0))
        if cfg.value_head_mode not in {"shared", "task"}:
            raise ValueError("value_head_mode must be shared or task")
        if cfg.value_head_mode == "task" and not cfg.task_names:
            raise ValueError("Task heads require ordered task_names")
        if len(set(cfg.task_names)) != len(cfg.task_names):
            raise ValueError("task_names must be unique")
        if cfg.task_names:
            self.register_buffer("task_target_mean", torch.zeros(len(cfg.task_names)))
            self.register_buffer("task_target_std", torch.ones(len(cfg.task_names)))
        if "vlm" in cfg.parts:
            self.visual = nn.Sequential(nn.LayerNorm(cfg.vl_hidden_dim), nn.Linear(cfg.vl_hidden_dim, cfg.d_model))
        if "cnn" in cfg.parts:
            self.cnn = SmallCNN(cfg.d_model)
        if "state" in cfg.parts:
            self.graph = GraphAttentionEncoder(
                cfg.robot_obs_dim, cfg.d_model, cfg.gnn_layers, cfg.attention_heads, cfg.dropout
            )
        elif cfg.formation_context:
            raise ValueError("Formation context is robot state; image-only critics cannot use it")
        self.fuse = nn.Sequential(nn.Linear(len(cfg.parts) * cfg.d_model, cfg.d_model), nn.GELU())
        if cfg.task_label_names:
            self.task_label = nn.Embedding(len(cfg.task_label_names), cfg.d_model)
        self.time_embedding = nn.Sequential(nn.Linear(1, cfg.d_model), nn.Tanh())
        if cfg.formation_context:
            # Continuous hold fraction and fraction of robots in the settling latch.
            self.context_embedding = nn.Linear(2, cfg.d_model, bias=False)
        layer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.attention_heads, dim_feedforward=4 * cfg.d_model,
            dropout=cfg.dropout, batch_first=True, norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(layer, cfg.temporal_layers, enable_nested_tensor=False)
        if cfg.head_type not in {"value", "outcome_time"}:
            raise ValueError("head_type must be value or outcome_time")
        if cfg.head_type == "outcome_time":
            from contract import RewardContract
            if not cfg.time_bin_edges or cfg.num_outcomes < 1 or cfg.reward_contract is None:
                raise ValueError("Outcome-time heads need time_bin_edges, num_outcomes and reward_contract")
            if cfg.value_head_mode != "shared":
                raise ValueError("Outcome-time heads are shared across tasks")
            self.contract = RewardContract(**cfg.reward_contract)
            bins, classes = len(cfg.time_bin_edges), cfg.num_outcomes + 1
            self.outcome_head = nn.Sequential(
                nn.LayerNorm(cfg.d_model), nn.Linear(cfg.d_model, 2 * cfg.d_model), nn.GELU(),
                nn.Linear(2 * cfg.d_model, bins * classes), nn.Unflatten(-1, (bins, classes)))
        if cfg.progress_head and cfg.head_type != "outcome_time":
            raise ValueError("The auxiliary progress head belongs to the outcome-time critic")
        if cfg.progress_head:
            self.progress_head = nn.Sequential(nn.LayerNorm(cfg.d_model), nn.Linear(cfg.d_model, 1))
        self.value_head = None if cfg.head_type == "outcome_time" else nn.Sequential(
            nn.LayerNorm(cfg.d_model), nn.Linear(cfg.d_model, cfg.d_model),
            # A K-output linear layer is K independent scalar affine heads.
            nn.GELU(), nn.Linear(cfg.d_model, len(cfg.task_names) if cfg.value_head_mode == "task" else 1),
        )

    def task_indices(self, batch, device):
        if "task_id" in batch:
            return batch["task_id"].to(device)
        names = batch.get("task_domain")
        if names is None:
            raise ValueError("Task-normalized inference requires task_domain or task_id")
        lookup = {name: i for i, name in enumerate(self.cfg.task_names)}
        return torch.tensor([lookup[name] for name in names], device=device)

    def normalize_targets(self, targets, batch):
        if self.cfg.task_names:
            ids = self.task_indices(batch, targets.device)
            return (targets - self.task_target_mean[ids]) / self.task_target_std[ids]
        return (targets - self.target_mean) / self.target_std

    def vlm_features(self, batch):
        features = batch.get("vl_features")
        if features is None:
            b, t = batch["frame_mask"].shape
            images = [image for clip in batch["images"] for image in clip]
            prompts = [prompt for prompt in batch["prompt"] for _ in range(t)]
            features = self.backbone(images, prompts).reshape(b, t, -1)
        return features.float()

    def forward(self, batch, return_normalized=False, return_outputs=False):
        encoded = []
        if "vlm" in self.cfg.parts:
            encoded.append(self.visual(self.vlm_features(batch)))
        if "cnn" in self.cfg.parts:
            encoded.append(self.cnn(batch["pixels"]))
        if "state" in self.cfg.parts:
            observations = (batch["robot_obs"] - self.obs_mean) / self.obs_std
            encoded.append(self.graph(observations, batch["adj"], batch["robot_mask"]))
        fused = self.fuse(torch.cat(encoded, dim=-1))
        fused = fused + self.time_embedding(batch["times"].unsqueeze(-1))
        if self.cfg.task_label_names:
            names = self.cfg.task_label_names
            ids = torch.tensor([names.index(task) for task in batch["task_domain"]], device=fused.device)
            fused = fused + self.task_label(ids)[:, None]
        if self.cfg.formation_context:
            fused = fused + self.context_embedding(batch["formation_context"].float())
        temporal = self.temporal(fused, src_key_padding_mask=~batch["frame_mask"])
        # Every clip contains only observations up to its anchor, which is always the last slot.
        last = temporal[:, -1]
        if self.cfg.head_type == "outcome_time":
            from contract import hazard_readout
            logits = self.outcome_head(last)
            result = dict(logits=logits)
            if self.cfg.progress_head:
                result["progress"] = torch.sigmoid(self.progress_head(last).squeeze(-1).float())
            if return_outputs:
                return result
            # Contract value V_c in common reward units; the shaped value is V_c - Phi(s).
            return hazard_readout(logits, self.cfg.time_bin_edges, self.contract)["value"]
        outputs = self.value_head(last)
        if self.cfg.task_names:
            ids = self.task_indices(batch, outputs.device)
            # Evaluate all heads before gathering: safe even for single-task DDP batches.
            if self.cfg.value_head_mode == "task":
                normalized = outputs.gather(1, ids[:, None]).squeeze(1)
            else:
                normalized = outputs[:, 0]
            if return_normalized:
                return normalized
            return normalized.float() * self.task_target_std[ids] + self.task_target_mean[ids]
        normalized = outputs.squeeze(-1)
        if return_normalized:
            return normalized
        return normalized * self.target_std + self.target_mean

    def checkpoint_state(self):
        if self.cfg.backbone_mode == "full":
            return {name: value.detach().cpu() for name, value in self.state_dict().items()}
        trainable = {name for name, p in self.named_parameters() if p.requires_grad}
        buffers = {name for name, _ in self.named_buffers() if not name.startswith("backbone.")}
        return {
            name: value.detach().cpu() for name, value in self.state_dict().items()
            if name in trainable or name in buffers
        }
