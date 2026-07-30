# utils/print_args.py

BOLD = "\033[1m"
RESET = "\033[0m"


def _section(title):
    print(f"\n{BOLD}{title}{RESET}")


def _row(*pairs, label_width=20, value_width=20):
    """Print up to two label/value pairs per line, aligned into columns."""
    line = "  "
    for label, value in pairs:
        line += f"{label:<{label_width}}{str(value):<{value_width}}"
    print(line)


def print_args(args):
    _section("Basic Config")
    _row(("Task Name:", args.task_name), ("Is Training:", args.is_training))
    _row(("Model ID:", args.model_id), ("Model:", args.model))

    _section("Data Loader")
    _row(("Data:", args.data), ("Root Path:", args.root_path))
    _row(("Data Path:", args.data_path), ("Features:", args.features))
    _row(("Target:", args.target), ("Freq:", args.freq))
    _row(("Checkpoints:", args.checkpoints))

    if args.task_name in ('long_term_forecast', 'short_term_forecast'):
        _section("Forecasting Task")
        _row(("Seq Len:", args.seq_len), ("Label Len:", args.label_len))
        _row(("Pred Len:", args.pred_len),
             ("Seasonal Patterns:", args.seasonal_patterns))
        _row(("Inverse:", args.inverse))

    _section("Model Parameters")
    _row(("Top k:", args.top_k), ("Num Kernels:", args.num_kernels))
    _row(("Enc In:", args.enc_in), ("Dec In:", args.dec_in))
    _row(("C Out:", args.c_out), ("d model:", args.d_model))
    _row(("n heads:", args.n_heads), ("e layers:", args.e_layers))
    _row(("d layers:", args.d_layers), ("d FF:", args.d_ff))
    _row(("Moving Avg:", args.moving_avg), ("Factor:", args.factor))
    _row(("Distil:", args.distil), ("Dropout:", args.dropout))
    _row(("Embed:", args.embed), ("Activation:", args.activation))
    _row(("Output Attention:", args.output_attention))

    _section("Run Parameters")
    _row(("Num Workers:", args.num_workers), ("Itr:", args.itr))
    _row(("Train Epochs:", args.train_epochs), ("Batch Size:", args.batch_size))
    _row(("Patience:", args.patience), ("Learning Rate:", args.learning_rate))
    _row(("Des:", args.des), ("Loss:", args.loss))
    _row(("Lradj:", args.lradj), ("Use Amp:", args.use_amp))

    _section("GPU")
    _row(("Use GPU:", args.use_gpu), ("GPU:", args.gpu))
    _row(("Use Multi GPU:", args.use_multi_gpu), ("Devices:", args.devices))
    print()
