# models/multiattllm.py

import os
from math import sqrt

import torch
import torch.nn as nn
from transformers import (
    AutoTokenizer,
    BertConfig, BertModel, BertTokenizer,
    GPT2Config, GPT2Model, GPT2Tokenizer,
    LlamaConfig, LlamaModel,
)
import transformers

from layers.embed import DataEmbedding, PatchEmbedding
from layers.self_attention_family import FullAttention, AttentionLayer
from layers.transformer_encdec import Decoder, DecoderLayer, Encoder, EncoderLayer
from layers.standardnorm import Normalize

transformers.logging.set_verbosity_error()


# The four backbones the paper actually compares (Section 3.5 / Fig. 10).
# GPT2 is the one used for every other reported result (Section 3.5).
LLM_BACKBONES = {
    'BERT': dict(hf_id='google-bert/bert-base-uncased',
                 config_cls=BertConfig, model_cls=BertModel, tokenizer_cls=BertTokenizer),
    'GPT2': dict(hf_id='openai-community/gpt2',
                 config_cls=GPT2Config, model_cls=GPT2Model, tokenizer_cls=GPT2Tokenizer),
    'LLAMA1B': dict(hf_id='meta-llama/Llama-3.2-1B',
                    config_cls=LlamaConfig, model_cls=LlamaModel, tokenizer_cls=AutoTokenizer),
    'LLAMA3B': dict(hf_id='meta-llama/Llama-3.2-3B',
                    config_cls=LlamaConfig, model_cls=LlamaModel, tokenizer_cls=AutoTokenizer),
}

DTYPE_MAP = {'float32': torch.float32,
             'bfloat16': torch.bfloat16, 'float16': torch.float16}


class FlattenHead(nn.Module):
    """Component ⑥ (Output Projection): flattens LLM patch outputs, projects to forecast length."""

    def __init__(self, nf, target_window, head_dropout=0.):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):  # x: [B, n_vars, d_ff, patch_nums]
        x = self.flatten(x)
        x = self.linear(x)
        return self.dropout(x)


class CrossAttentionLayer(nn.Module):
    """
    Component ②: Cross-Attention. Queries come from time-series patches
    (d_model), keys/values come from the (projected) LLM vocabulary
    embeddings (d_llm) — paper eq. 2-4.
    """

    def __init__(self, d_model, n_heads, d_keys, d_llm, attention_dropout=0.1):
        super().__init__()
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding):
        # target_embedding: [B, num_patches, d_model]  (time series)
        # source/value_embedding: [num_tokens, d_llm]  (LLM vocab, projected)
        B, T, _ = target_embedding.shape
        S, _ = source_embedding.shape
        H = self.n_heads

        q = self.query_projection(target_embedding).view(B, T, H, -1)
        k = self.key_projection(source_embedding).view(S, H, -1)
        v = self.value_projection(value_embedding).view(S, H, -1)

        out = self._reprogram(q, k, v)
        out = out.reshape(B, T, -1)
        return self.out_projection(out)

    def _reprogram(self, q, k, v):
        # eq. 3-4
        B, L, H, E = q.shape
        scale = 1. / sqrt(E)
        scores = torch.einsum("blhe,she->bhls", q, k)
        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        return torch.einsum("bhls,she->blhe", A, v)


class LLMBlock(nn.Module):
    """Components ①②③: word projection, patching, cross-attention reprogramming, frozen LLM, output head."""

    def __init__(self, configs):
        super().__init__()
        self.device = configs.device
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.d_ff = configs.d_ff
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.dtype = DTYPE_MAP[getattr(configs, 'llm_dtype', 'float32')]

        if configs.llm_model not in LLM_BACKBONES:
            raise ValueError(
                f"llm_model must be one of {list(LLM_BACKBONES)}, got '{configs.llm_model}'")
        backbone = LLM_BACKBONES[configs.llm_model]

        weights_dir = os.path.join(
            getattr(configs, 'llm_weights_dir', './weights'), configs.llm_model)
        os.makedirs(weights_dir, exist_ok=True)

        llm_config = backbone['config_cls'].from_pretrained(
            backbone['hf_id'], cache_dir=weights_dir)
        # e.g. 6 of GPT2's 12 (Table 3)
        llm_config.num_hidden_layers = configs.llm_layers
        llm_config.output_attentions = True
        llm_config.output_hidden_states = True

        self.llm_model = backbone['model_cls'].from_pretrained(
            backbone['hf_id'], config=llm_config, cache_dir=weights_dir, trust_remote_code=True,
        ).to(device=self.device, dtype=self.dtype)

        self.tokenizer = backbone['tokenizer_cls'].from_pretrained(
            backbone['hf_id'], cache_dir=weights_dir, trust_remote_code=True,
        )
        if self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
            self.tokenizer.pad_token = '[PAD]'

        self.d_llm = getattr(llm_config, 'hidden_size', None) or getattr(
            llm_config, 'n_embd', None)
        if self.d_llm is None:
            raise ValueError(
                f"Could not determine hidden size for {configs.llm_model}")

        # ③ Frozen LLM — no weights updated (paper eq. 5)
        for p in self.llm_model.parameters():
            p.requires_grad = False

        self.patch_embedding = PatchEmbedding(
            configs.d_model, self.patch_len, self.stride, configs.dropout)
        self.patch_nums = int(
            (configs.seq_len - self.patch_len) / self.stride + 2)

        # ① Word Projection — compresses the LLM's full vocabulary down to
        # `num_tokens` domain-relevant "words" (paper eq. 1; paper text says
        # d_wproj=2000, the original repo hardcodes 3000 — configurable here).
        self.word_embeddings = self.llm_model.get_input_embeddings().weight
        self.vocab_size = self.word_embeddings.shape[0]
        self.num_tokens = getattr(configs, 'num_tokens', 2000)
        self.word_projection = nn.Linear(self.vocab_size, self.num_tokens).to(
            device=self.device, dtype=self.dtype)

        self.head_nf = self.d_ff * self.patch_nums
        self.output_projection = FlattenHead(
            self.head_nf, self.pred_len + configs.label_len, head_dropout=configs.dropout
        ).to(device=self.device, dtype=self.dtype)

        # ② Cross-Attention
        self.crossattention_layer = CrossAttentionLayer(
            configs.d_model, configs.n_heads, self.d_ff, self.d_llm
        ).to(device=self.device, dtype=self.dtype)

        self.normalize_layers = Normalize(
            configs.enc_in, affine=False).to(device=self.device)
        self.patch_embedding.to(device=self.device, dtype=self.dtype)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        return self.forecast(x_enc)

    def forecast(self, x_enc):
        # Step 1: instance normalization
        x_enc = self.normalize_layers(x_enc, 'norm')

        # Step 2: word projection — eq. 1
        word_embeddings = self.word_projection(
            self.word_embeddings.to(dtype=self.dtype).permute(1, 0)
        ).permute(1, 0)

        # Step 3: patch the (already-target-only) input
        x_enc = x_enc.permute(0, 2, 1).contiguous().to(dtype=self.dtype)
        enc_out, n_vars = self.patch_embedding(x_enc)

        # Step 4: cross-attention reprogramming — eq. 2-4
        enc_out = self.crossattention_layer(
            enc_out, word_embeddings, word_embeddings)

        # Step 5: frozen LLM — eq. 5
        dec_out = self.llm_model(inputs_embeds=enc_out).last_hidden_state
        dec_out = dec_out[:, :, :self.d_ff]  # truncate hidden dim to d_ff

        # Step 6: reshape + project to forecast horizon
        dec_out = torch.reshape(
            dec_out, (-1, n_vars, dec_out.shape[-2], dec_out.shape[-1]))
        dec_out = dec_out.permute(0, 1, 3, 2).contiguous()
        dec_out = self.output_projection(dec_out[:, :, :, -self.patch_nums:])
        dec_out = dec_out.permute(0, 2, 1).contiguous()

        # Step 7: denormalize
        return self.normalize_layers(dec_out, 'denorm')


class Model(nn.Module):
    """
    MultiAttLLM. Two parallel branches:
      - target features  -> LLMBlock (①②③)
      - covariate features -> Transformer Encoder (④, as implemented in the
        source repo — note this is a fuller mechanism than the "simple
        linear layer" the paper's prose describes for Component ④; kept
        as-is since this is the code that produced the paper's reported
        numbers, not a literal transcription of the prose)
    ...then fused via a Decoder-style cross-attention block (⑤) and
    projected to the target variables (⑥).
    """

    def __init__(self, configs):
        super().__init__()
        self.pred_len = configs.pred_len
        self.c_out = configs.c_out

        # ④ Covariate encoder
        self.enc_embedding = DataEmbedding(
            configs.enc_in - self.c_out, configs.d_model, configs.embed, configs.freq, configs.dropout
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(mask_flag=False, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention),
                        configs.d_model, configs.n_heads,
                    ),
                    configs.d_model, 4 * configs.d_model,
                    dropout=configs.dropout, activation=configs.activation,
                )
                # not specified for MultiAttLLM in Table 3 — pick a value
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model),
        )

        # ①②③ LLM branch (target features)
        self.LLM_encoder = LLMBlock(configs)

        # ⑤ Fusion decoder
        self.dec_embedding = DataEmbedding(
            configs.c_out, configs.d_model, configs.embed, configs.freq, configs.dropout
        )
        self.selfattention_layer = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        FullAttention(
                            mask_flag=True, attention_dropout=configs.dropout, output_attention=False),
                        configs.d_model, configs.n_heads,
                    ),
                    AttentionLayer(
                        FullAttention(
                            mask_flag=False, attention_dropout=configs.dropout, output_attention=False),
                        configs.d_model, configs.n_heads,
                    ),
                    configs.d_model, 4 * configs.d_model,
                    dropout=configs.dropout, activation=configs.activation,
                )
                for _ in range(configs.d_layers)  # 4, per Table 3
            ],
            norm_layer=nn.LayerNorm(configs.d_model),
        )

        # ⑥ Output projection
        self.out_projection = nn.Linear(configs.d_model, configs.c_out)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        x_enc_other = x_enc[:, :, :-self.c_out]   # covariates
        x_enc_target = x_enc[:, :, -self.c_out:]  # targets

        enc_out_target = self.LLM_encoder(
            x_enc_target, x_mark_enc, x_dec, x_mark_dec)
        enc_out_other, _ = self.encoder(
            self.enc_embedding(x_enc_other, x_mark_enc))

        dec_in = self.dec_embedding(enc_out_target, x_mark_dec)
        dec_out = self.selfattention_layer(
            dec_in, enc_out_other, x_mask=None, cross_mask=None)

        return self.out_projection(dec_out)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]
