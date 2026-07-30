# exp/exp_basic.py

import os

import torch

from models import multiattllm


class ExpBasic:
    """
    Base experiment class: builds the model and picks a device.
    Only MultiAttLLM is registered — see /areas/multiattllm.md for why
    the other baselines from the original repo aren't reproduced here.
    """

    def __init__(self, args):
        self.args = args
        self.model_dict = {'MultiAttLLM': multiattllm}
        self.f_dim = self.args.c_out

        self.device = torch.device(args.device) if getattr(
            args, 'device', None) else self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu and torch.cuda.device_count() > 1:
            model = torch.nn.DataParallel(
                model, device_ids=[int(d) for d in self.args.devices.split(',')])
        return model

    def _acquire_device(self):
        if self.args.use_gpu and torch.cuda.is_available():
            os.environ["CUDA_VISIBLE_DEVICES"] = (
                self.args.devices if self.args.use_multi_gpu else str(
                    self.args.gpu)
            )
            device = torch.device(f'cuda:{self.args.gpu}')
            print(f'Use GPU: cuda:{self.args.gpu}')
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self, flag):
        raise NotImplementedError

    def vali(self, vali_data, vali_loader, criterion):
        raise NotImplementedError

    def train(self, setting):
        raise NotImplementedError

    def test(self, setting, test, path):
        raise NotImplementedError
