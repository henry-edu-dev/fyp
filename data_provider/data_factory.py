# data_provider/data_factory.py

import torch
from torch.utils.data import DataLoader

from data_provider.data_loader_custom import Dataset_Custom
from utils.tools import seed_worker


def data_provider(args, flag):
    timeenc = 0 if args.embed != 'timeF' else 1
    is_eval = flag in ('val', 'test')

    dataset = Dataset_Custom(
        configs=args,
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=args.freq,
        percent=args.percent,
        scale=args.scale,
    )

    # Only train shuffles, and only train drops a trailing partial batch —
    # val/test must see every window, deterministically, every run, since
    # val loss drives checkpoint selection (EarlyStopping) and test loss
    # is what you report.
    shuffle = not is_eval
    drop_last = not is_eval
    batch_size = 1 if flag == 'test' else args.batch_size

    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(getattr(args, 'seed', 2024))

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        drop_last=drop_last,
        worker_init_fn=seed_worker if args.num_workers > 0 else None,
        generator=generator,
    )
    return dataset, loader
