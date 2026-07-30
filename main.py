# main.py

import os
from datetime import datetime

import torch

from config.electricity_config import ElectricityConfig
from config.multiattllm_config import MultiAttLLMConfig
from exp.exp_forecasting import ExpForecast
from utils.print_args import print_args
from utils.tools import dotdict, set_seed


def build_setting(configs) -> str:
    """
    Human-readable AND unique per run: the hyperparameter substring lets
    you tell configs apart at a glance; the timestamp guarantees two runs
    with IDENTICAL hyperparameters (e.g. repeated runs to check run-to-run
    variance) never collide or silently overwrite each other's results.
    """
    timestamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    return (
        f"{configs.model}_{os.path.splitext(configs.data_path)[0]}_"
        f"sl{configs.seq_len}_pl{configs.pred_len}_"
        f"dm{configs.d_model}_dff{configs.d_ff}_llm{configs.llm_model}_"
        f"seed{configs.seed}_{timestamp}"
    )


def main():
    elec = ElectricityConfig()
    model_cfg = MultiAttLLMConfig()

    device = 'cuda' if (elec.use_gpu and torch.cuda.is_available()) else 'cpu'
    configs = dotdict({**vars(elec), **vars(model_cfg), 'device': device})

    set_seed(configs.seed)

    # created once, reused on every subsequent run — safe to call every time
    for directory in (configs.checkpoints, configs.llm_weights_dir, './results'):
        os.makedirs(directory, exist_ok=True)

    print_args(configs)

    setting = build_setting(configs)
    print(f"\nRun: {setting}\n")

    exp = ExpForecast(configs)

    if configs.is_training:
        exp.train(setting)

    pred_df, metrics_df = exp.test(
        setting, load_checkpoint=not configs.is_training)
    print("\nDone.")
    print(metrics_df)


if __name__ == '__main__':
    main()
