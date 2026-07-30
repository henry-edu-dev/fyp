# config/electricity_config.py

from dataclasses import dataclass, field
from typing import List


@dataclass
class ElectricityConfig:
    """
    Dataset, windowing, and training-loop settings. Model architecture
    hyperparameters live in multiattllm_config.py — main.py merges both
    into one flat config object before constructing Dataset_Custom/Model.
    """

    # --- Task / run identity ---
    task_name: str = 'long_term_forecast'
    is_training: bool = True
    model_id: str = 'multiattllm_tokyo'
    seed: int = 2024
    model: str = 'MultiAttLLM'   # exp_basic.py looks this up in its model_dict

    # --- Data location ---
    root_path: str = './dataset'
    data_path: str = 'tokyo.csv'          # region this run trains/evaluates on
    source_data_path: str = 'tokyo.csv'   # region the scaler is fit on
    # ^ source_data_path == data_path for normal runs. For zero-shot
    #   evaluation (Section 4.6 / Table 8: train on one region, test on
    #   the other three with no fine-tuning), keep source_data_path fixed
    #   at the training region and only change data_path per test run.
    checkpoints: str = './checkpoints'

    # --- Columns ---
    # All non-date columns from the CSV. Order doesn't matter — Dataset_Custom
    # re-sorts to [covariates..., targets...] itself based on `target` below.
    feature_cols: List[str] = field(default_factory=lambda: [
        'electricity', 'nuclear', 'coal', 'hydro', 'geothermal', 'biomass',
        'solar', 'solar_curtailment', 'wind', 'wind_curtailment',
        'water_pumping', 'interconnection', 'temperature', 'relative_humidity',
        'precipitation', 'dew_point', 'vapor_pressure', 'wind_speed',
        'sunshine_duration', 'snowfall', 'global_horizontal_irradiance',
        'renewable_energy',
    ])
    # Section 3.5 / Fig. 9: demand, fossil generation, renewable generation.
    # 'coal' is this dataset's fossil-generation column — see note above.
    target: List[str] = field(default_factory=lambda: [
                              'electricity', 'coal', 'renewable_energy'])

    features: str = 'M'          # multivariate in, multivariate subset out
    scale: bool = True
    embed: str = 'timeF'         # -> timeenc=1 in data_factory -> utils/timefeatures.py
    freq: str = 'h'              # hourly data (Section 3.1)
    percent: int = 100

    # --- Shape, kept explicit (not computed) so a mismatch with feature_cols/
    # target fails loudly in __post_init__ instead of silently producing the
    # wrong tensor shapes deep inside the model. ---
    enc_in: int = 22             # len(feature_cols)
    c_out: int = 3               # len(target)
    forecast_dim: int = 19       # len(feature_cols) - len(target)

    # --- Windowing ---
    seq_len: int = 72            # 3-day lookback (paper: 72h)
    label_len: int = 0           # no overlap — Section 3.3's "interval-output" protocol
    pred_len: int = 168          # 1-week horizon (paper: 168h)

    # --- Split ---
    # Paper (Section 3.3): train 2018-2021, val 2022, test 2023.
    # These are ROW COUNTS, not dates — Dataset_Custom slices by position.
    # Verify against your actual tokyo.csv before trusting these numbers
    # (see snippet below); they assume the CSV starts exactly at 2018-01-01
    # and runs through 2023-12-31 with no gaps.
    num_train: int = 35064       # 2018-2021 (365+365+366+365 days) x 24h
    num_test: int = 8760         # 2023 (365 days) x 24h
    # num_vali is computed automatically as len(df) - num_train - num_test

    # --- Training loop (Section 2.4) ---
    batch_size: int = 24
    num_workers: int = 4
    itr: int = 1
    train_epochs: int = 10
    patience: int = 3
    learning_rate: float = 0.001
    des: str = 'multiattllm'
    loss: str = 'MSE'
    lradj: str = 'PEMS'          # x0.95 decay per epoch, matches paper's schedule
    use_amp: bool = False
    # de-standardize before computing metrics — paper reports MAE/RMSE in MWh
    inverse: bool = True

    # --- Device ---
    use_gpu: bool = True
    gpu: int = 0
    use_multi_gpu: bool = False
    devices: str = '0'

    def __post_init__(self):
        assert len(self.feature_cols) == self.enc_in, \
            f"enc_in ({self.enc_in}) must equal len(feature_cols) ({len(self.feature_cols)})"
        assert len(self.target) == self.c_out, \
            f"c_out ({self.c_out}) must equal len(target) ({len(self.target)})"
        assert self.enc_in - self.c_out == self.forecast_dim, \
            f"forecast_dim ({self.forecast_dim}) must equal enc_in - c_out ({self.enc_in - self.c_out})"
        assert set(self.target).issubset(set(self.feature_cols)), \
            "every target column must also appear in feature_cols"
