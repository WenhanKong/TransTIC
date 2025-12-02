from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class LoRAConfig:
    enabled: bool = True
    rank: int = 0
    alpha: float = 1.0
    dropout: float = 0.0
    targets: tuple = ()
    
    def __post_init__(self):
        t = self.targets or ()
        if isinstance(t, str):
            t = (t,)
        self.targets = tuple(s.lower() for s in t)
    
    def is_active(self, name: str) -> bool:
        if not self.enabled or self.rank <= 0:
            return False
        if not self.targets:
            return True
        return name.lower() in self.targets

class LoRALinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True, lora_config: LoRAConfig=None, target: str=None):
        super().__init__(in_features, out_features, bias)
        self._setup_lora(lora_config, target)
    
    def _setup_lora(self, cfg, target):
        active = cfg and target and cfg.is_active(target)
        if not active:
            self.lora_A = None
            self.lora_B = None
            self.lora_rank = 0
            self.lora_scaling = 1.0
            self.lora_dropout = nn.Identity()
            return
        r = cfg.rank
        self.lora_rank = r
        self.lora_scaling = cfg.alpha / float(r)
        self.lora_dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()
        self.register_parameter('lora_A', nn.Parameter(torch.zeros((r, self.in_features))))
        self.register_parameter('lora_B', nn.Parameter(torch.zeros((self.out_features, r))))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        y = F.linear(x, self.weight, self.bias)
        if self.lora_rank > 0:
            z = self.lora_dropout(x)
            z = F.linear(z, self.lora_A)
            z = F.linear(z, self.lora_B)
            y = y + z * self.lora_scaling
        return y