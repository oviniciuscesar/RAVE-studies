
import os, torch
import torch.nn as nn
from typing import List
from export import VariationalScriptedRAVE, DiscreteScriptedRAVE, WasserteinScriptedRAVE, SphericalScriptedRAVE
import rave
import gin
from typing import List, Optional

class RaveTSWrapper(nn.Module):
    def __init__(self, core: nn.Module, m_buffer_size: int = 4096, out_channels: int = 1):
        super().__init__()
        self.core = core
        self.m_buffer_size = int(m_buffer_size)
        self.max_buffer_size = int(max(16384, m_buffer_size))
        
        # torch.ts~ espera exatamente estes atributos:
        self.forward_in_ch: int = 1
        self.forward_out_ch: int = int(out_channels)
        self.encode_in_ch: int = 1
        self.encode_out_ch: int = int(out_channels)
        self.decode_in_ch: int = 1
        self.decode_out_ch: int = int(out_channels)

        self.in_ratio: int = 1
        self.out_ratio: int = 1

        # se o core precisar de N canais na entrada, fazemos upmix interno
        self.core_in_ch: int = int(getattr(core, "n_channels", 1))

        # métodos expostos ao host
        self._methods: List[str] = ["forward", "process"]
        self._attributes: List[str] = [
            "forward_in_ch", "forward_out_ch",
            "process_in_ch", "process_out_ch",
            "m_buffer_size", "max_buffer_size"
        ]
    @torch.jit.export
    def get_methods(self) -> List[str]: return self._methods

    @torch.jit.export
    def get_attributes(self) -> List[str]: return self._attributes

    def _normalize_in(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2: x = x.unsqueeze(0)
        if not (x.dim()==3 and x.size(1)==1): raise RuntimeError("Entrada deve ser [1,T] ou [B,1,T]")
        if self.core_in_ch != 1:
            x = x.expand(x.size(0),1,x.size(2)).repeat(1,self.core_in_ch,1)
        return x
    
    def _normalize_out(self, y: torch.Tensor) -> torch.Tensor:
        if y.dim()==3 and y.size(1)>=1: return y[:, :1, :].squeeze(1)
        if y.dim()==2: return y
        raise RuntimeError("Saída inesperada.")
    
    @torch.jit.export
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.core.forward(self._normalize_in(x))
        return self._normalize_out(y)
    
    @torch.jit.export
    def process(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)


def _resolve_config_path(cfg: str) -> str:    # aceita caminho absoluto/relativo ou nome (ex: v2.gin)
    if cfg is None:
        return None
    if os.path.isfile(cfg):
        return cfg
    # tentar resolver nome simples dentro do pacote rave
    if not cfg.endswith(".gin"):
        cfg = cfg + ".gin"
    pkg_dir = os.path.dirname(rave.__file__)
    cand = [
        os.path.join(os.getcwd(), cfg),
        os.path.join(pkg_dir, cfg),
        os.path.join(pkg_dir, "configs", cfg),
    ]
    for c in cand:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError(f"Config .gin não encontrado: {cfg}")


def load_scripted_rave(run_path: str, channels: int = 1, target_sr: Optional[int] = None, config_path: Optional[str] = None):
     # aceitar arquivo .ckpt direto ou diretório contendo .ckpt
    # aceitar arquivo .ckpt direto ou diretório contendo .ckpt
    if os.path.isfile(run_path) and run_path.endswith(".ckpt"):
        ckpt = run_path
    else:
        cand = []
        ckpt_dir = os.path.join(run_path, "checkpoints")
        if os.path.isdir(ckpt_dir):
            cand += [os.path.join(ckpt_dir, f) for f in os.listdir(ckpt_dir) if f.endswith(".ckpt")]
        else:
            # busca recursiva por .ckpt dentro de run_path
            for root, _, files in os.walk(run_path):
                cand += [os.path.join(root, f) for f in files if f.endswith(".ckpt")]
        if not cand:
            raise FileNotFoundError(f"Nenhum .ckpt encontrado em {run_path}")
        ckpt = sorted(cand)[-1]
     # carrega modelo RAVE do pacote
    # pretrained = rave.RAVE.load_from_checkpoint(ckpt, strict=False)
     # escolhe classe Scripted (variacional/discrete/etc) conforme encoder

    # carregar config .gin (obrigatório para instanciar RAVE)
    gin.clear_config()
    if config_path is None:
        # tentativa: procurar .gin no diretório do run/ckpt
        base_dir = run_path if os.path.isdir(run_path) else os.path.dirname(run_path)
        gins = [os.path.join(base_dir, f) for f in os.listdir(base_dir) if f.endswith(".gin")] if os.path.isdir(base_dir) else []
        if gins:
            config_to_use = gins[0]
        else:
            raise RuntimeError("Passe --config apontando para o .gin usado no treino (não foi encontrado automaticamente).")
    else:
        config_to_use = _resolve_config_path(config_path)
    gin.parse_config_file(config_to_use)

    # carrega modelo RAVE do pacote
    pretrained = rave.RAVE.load_from_checkpoint(ckpt, strict=False, map_location="cpu")

    for m in pretrained.modules():
        if hasattr(m, "weight_g"):
            try:
                nn.utils.remove_weight_norm(m)
            except Exception:
                pass
    # remover parametrizations.weight_norm (novo API) se existir
    try:
        from torch.nn.utils import parametrize as _parametrize
        for m in pretrained.modules():
            if hasattr(m, "parametrizations") and hasattr(m.parametrizations, "weight"):
                try:
                    _parametrize.remove_parametrizations(m, "weight", leave_parametrized=False)
                except Exception:
                    pass
    except Exception:
        pass
    pretrained.eval()

    enc = pretrained.encoder.__class__.__name__.lower()
    if "discrete" in enc or hasattr(pretrained.encoder, "rvq"):
        core = DiscreteScriptedRAVE(pretrained, channels=channels, target_sr=target_sr)
    elif "wassertein" in enc:
        core = WasserteinScriptedRAVE(pretrained, channels=channels, target_sr=target_sr)
    elif "spherical" in enc:
        core = SphericalScriptedRAVE(pretrained, channels=channels, target_sr=target_sr)
    else:
        core = VariationalScriptedRAVE(pretrained, channels=channels, target_sr=target_sr)
    core.eval()
    return core

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="./exports")
    ap.add_argument("--name", default="rave_torchts")
    ap.add_argument("--buffer", type=int, default=4096)
    ap.add_argument("--channels", type=int, default=1)
    ap.add_argument("--sr", type=int, default=None)
    ap.add_argument("--config", type=str, required=True, help="caminho para o .gin usado no treino (ex: v2.gin ou caminho absoluto)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    core = load_scripted_rave(args.run, channels=args.channels, target_sr=args.sr, config_path=args.config)
    wrapper = RaveTSWrapper(core, m_buffer_size=args.buffer, out_channels=1).eval()
    ts = torch.jit.script(wrapper)
    out_path = os.path.join(args.out, f"{args.name}.ts")
    ts.save(out_path)
    print("Salvo:", out_path)
