# config/multiattllm_config.py

from dataclasses import dataclass


@dataclass
class MultiAttLLMConfig:
    """
    Model architecture hyperparameters. Values marked (Table 3) come
    straight from the paper; values marked (not specified) aren't pinned
    down anywhere in the paper and are reasonable defaults you may want
    to tune or justify separately in your write-up.
    """

    # --- Core dims (Table 3) ---
    d_model: int = 64
    d_ff: int = 128
    d_layers: int = 4             # fusion decoder layers (Table 3)
    llm_layers: int = 6           # of GPT2's 12 layers (Table 3)

    # --- Not specified by the paper for MultiAttLLM ---
    n_heads: int = 8              # Table 3 gives no value for any model's head count
    # covariate-encoder depth; §2.2④ calls the extractor "simple" — starting shallow
    e_layers: int = 1
    dropout: float = 0.1
    activation: str = 'gelu'
    # patching only appears in the source code, not in eq. 1-5 — see note below
    patch_len: int = 16
    stride: int = 8

    # --- Word projection, Component ① ---
    # Paper text (§2.2①) states d_wproj = 2000; the original repo code
    # hardcodes 3000. Using the paper's stated value here.
    num_tokens: int = 2000

    # --- Frozen LLM backbone ---
    # paper's chosen backbone (§3.5); also 'BERT', 'LLAMA1B', 'LLAMA3B'
    llm_model: str = 'GPT2'
    # set 'bfloat16' on GPU to chase the paper's reported memory savings
    llm_dtype: str = 'float32'
    llm_weights_dir: str = './weights'

    # --- Set by main.py, not chosen here ---
    output_attention: bool = False
    # main.py overwrites this from ElectricityConfig.use_gpu/gpu
    device: str = 'cpu'
