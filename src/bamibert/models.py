"""4 kiến trúc mô hình ABSA: BiLSTM (DL cơ bản) và 3 kiến trúc trên BamiBERT (M1, M3, M6).

- BiLSTM: 2-layer Bidirectional LSTM + Attention Pooling (train từ đầu, không pretrain)
- M1: Shared Encoder + Linear Head (dùng vector [CLS])
- M3: Aspect-Conditioned Cross-Attention (10 aspect queries truy xuất từ token memory)
- M6: Aspect-Opinion Binding + MIL (chấm sentiment từng token rồi tổng hợp bằng trọng số attention)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from src.common.labels import ASPECTS
from src.bamibert.dataset import DEFAULT_BACKBONE


def _load_encoder(backbone_name: str, encoder_revision: str | None = None, encoder_config=None) -> nn.Module:
    """Tải encoder BamiBERT (hoặc khởi tạo từ config có sẵn để tránh tải lại weights)."""
    if encoder_config is not None:
        try:
            return AutoModel.from_config(encoder_config, add_pooling_layer=False)
        except TypeError:
            return AutoModel.from_config(encoder_config)

    pretrained_kwargs = {}
    if encoder_revision:
        pretrained_kwargs["revision"] = encoder_revision
    try:
        return AutoModel.from_pretrained(
            backbone_name, add_pooling_layer=False, **pretrained_kwargs
        )
    except TypeError:
        return AutoModel.from_pretrained(backbone_name, **pretrained_kwargs)


def combine_aspect_sentiment_log_probs(
    aspect_logits: torch.Tensor,
    sent_log_probs: torch.Tensor,
) -> torch.Tensor:
    """Kết hợp xác suất aspect xuất hiện và phân phối sentiment có điều kiện thành phân phối 4 lớp.

    Args:
        aspect_logits: (B, A) logits phát hiện aspect.
        sent_log_probs: (B, A, 3) log-xác suất cho [positive, negative, neutral].
    Returns:
        joint_log_probs: (B, A, 4) log-xác suất cho [none, positive, negative, neutral].
    """
    aspect_logits = aspect_logits.float()
    sent_log_probs = sent_log_probs.float()
    log_p_absent = F.logsigmoid(-aspect_logits).unsqueeze(-1)
    log_p_present = F.logsigmoid(aspect_logits).unsqueeze(-1)
    return torch.cat([log_p_absent, log_p_present + sent_log_probs], dim=-1)


def compute_absa_loss(joint_log_probs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """NLL loss trên phân phối chung 4 lớp.

    Với nhãn none (0), gradient chỉ đi vào nhánh aspect.
    Với nhãn sentiment (1, 2, 3), gradient đi vào cả nhánh aspect lẫn nhánh sentiment.
    """
    return F.nll_loss(joint_log_probs.reshape(-1, 4), labels.reshape(-1))


class M1Model(nn.Module):
    """M1 — Shared Encoder + Linear Head trên token đầu tiên ([CLS])."""

    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE,
        backbone_revision: str | None = None,
        num_aspects: int = len(ASPECTS),
        dropout: float = 0.1,
        encoder_config=None,
    ) -> None:
        super().__init__()
        self.num_aspects = num_aspects
        self.encoder = _load_encoder(
            backbone_name, encoder_revision=backbone_revision, encoder_config=encoder_config
        )
        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_aspects * 4)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        hidden = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state  # (B, L, H)

        cls_repr = self.dropout(hidden[:, 0, :])  # (B, H)
        logits = self.classifier(cls_repr).view(input_ids.size(0), self.num_aspects, 4)  # (B, A, 4)
        joint_log_probs = F.log_softmax(logits.float(), dim=-1)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, 4), labels.reshape(-1))

        return {
            "logits": logits,
            "joint_log_probs": joint_log_probs,
            "loss": loss,
        }


class M3Model(nn.Module):
    """M3 — Aspect-Conditioned Cross-Attention với 10 learnable aspect queries."""

    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE,
        backbone_revision: str | None = None,
        num_aspects: int = len(ASPECTS),
        d_model: int = 256,
        num_heads: int = 4,
        dropout: float = 0.1,
        encoder_config=None,
    ) -> None:
        super().__init__()
        self.num_aspects = num_aspects
        self.d_model = d_model
        self.encoder = _load_encoder(
            backbone_name, encoder_revision=backbone_revision, encoder_config=encoder_config
        )
        hidden_size = self.encoder.config.hidden_size

        self.token_proj = nn.Sequential(
            nn.Linear(hidden_size, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        self.aspect_queries = nn.Parameter(torch.empty(num_aspects, d_model))
        nn.init.normal_(self.aspect_queries, mean=0.0, std=0.02)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.aspect_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Hai head dùng chung cho mọi aspect; sự khác biệt đến từ aspect query
        self.aspect_head = nn.Linear(d_model, 1)
        self.sentiment_head = nn.Linear(d_model, 3)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        if (attention_mask.sum(dim=-1) == 0).any():
            raise ValueError("attention_mask có mẫu toàn 0 (không có token hợp lệ).")
        bsz = input_ids.size(0)
        hidden = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state  # (B, L, H)

        token_memory = self.token_proj(hidden)  # (B, L, D)
        queries = self.aspect_queries.unsqueeze(0).expand(bsz, -1, -1)  # (B, A, D)
        key_padding_mask = attention_mask == 0  # (B, L), True = vị trí pad cần bỏ qua

        attn_out, _ = self.cross_attn(
            query=queries,
            key=token_memory,
            value=token_memory,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )  # (B, A, D)

        aspect_repr = self.aspect_norm(queries + self.dropout(attn_out))  # (B, A, D)
        aspect_logits = self.aspect_head(aspect_repr).squeeze(-1).float()  # (B, A)
        sent_log_probs = F.log_softmax(self.sentiment_head(aspect_repr).float(), dim=-1)  # (B, A, 3)
        joint_log_probs = combine_aspect_sentiment_log_probs(aspect_logits, sent_log_probs)

        loss = compute_absa_loss(joint_log_probs, labels) if labels is not None else None
        return {
            "joint_log_probs": joint_log_probs,
            "aspect_logits": aspect_logits,
            "sent_log_probs": sent_log_probs,
            "loss": loss,
        }


class M6Model(nn.Module):
    """M6 — Aspect-Opinion Binding + Weighted MIL trên từng token evidence."""

    def __init__(
        self,
        backbone_name: str = DEFAULT_BACKBONE,
        backbone_revision: str | None = None,
        num_aspects: int = len(ASPECTS),
        d_model: int = 256,
        num_heads: int = 4,
        dropout: float = 0.1,
        encoder_config=None,
    ) -> None:
        super().__init__()
        self.num_aspects = num_aspects
        self.d_model = d_model
        self.encoder = _load_encoder(
            backbone_name, encoder_revision=backbone_revision, encoder_config=encoder_config
        )
        hidden_size = self.encoder.config.hidden_size

        self.token_proj = nn.Sequential(
            nn.Linear(hidden_size, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )
        self.aspect_queries = nn.Parameter(torch.empty(num_aspects, d_model))
        nn.init.normal_(self.aspect_queries, mean=0.0, std=0.02)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.aspect_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.aspect_head = nn.Linear(d_model, 1)

        # Binding MLP: kết hợp (aspect_query, token, aspect_query * token) -> 3 lớp sentiment
        self.binding_mlp = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 3),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        if (attention_mask.sum(dim=-1) == 0).any():
            raise ValueError("attention_mask có mẫu toàn 0 (không có token hợp lệ).")
        bsz, seq_len = input_ids.shape
        hidden = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).last_hidden_state  # (B, L, H)

        token_memory = self.token_proj(hidden)  # (B, L, D)
        queries = self.aspect_queries.unsqueeze(0).expand(bsz, -1, -1)  # (B, A, D)
        key_padding_mask = attention_mask == 0  # (B, L), True = pad

        attn_out, attn_weights = self.cross_attn(
            query=queries,
            key=token_memory,
            value=token_memory,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=True,
        )  # attn_out: (B, A, D), attn_weights: (B, A, L)

        # Nhánh phát hiện aspect
        aspect_repr = self.aspect_norm(queries + self.dropout(attn_out))  # (B, A, D)
        aspect_logits = self.aspect_head(aspect_repr).squeeze(-1).float()  # (B, A)

        # Chuẩn hóa lại MIL weights sau attention dropout và mask pad để tổng luôn bằng 1
        valid_mask = attention_mask.unsqueeze(1).float()  # (B, 1, L)
        mil_weights = attn_weights.float() * valid_mask  # (B, A, L)
        weight_sum = mil_weights.sum(dim=-1, keepdim=True)
        uniform_weights = valid_mask / valid_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        mil_weights = torch.where(
            weight_sum > 1e-8,
            mil_weights / weight_sum.clamp(min=1e-8),
            uniform_weights,
        )

        # Nhánh Binding MLP chấm sentiment của từng cặp (aspect_query, token)
        q_exp = queries.unsqueeze(2).expand(bsz, self.num_aspects, seq_len, self.d_model)
        t_exp = token_memory.unsqueeze(1).expand(bsz, self.num_aspects, seq_len, self.d_model)
        pair_feat = torch.cat([q_exp, t_exp, q_exp * t_exp], dim=-1)  # (B, A, L, 3*D)
        token_sent_logits = self.binding_mlp(pair_feat)  # (B, A, L, 3)
        token_sent_log_probs = F.log_softmax(token_sent_logits.float(), dim=-1)

        # Tổng hợp Weighted MIL trong log-space (tránh 0 * -inf = NaN)
        pos_mask = mil_weights > 1e-12
        log_mil_weights = torch.where(
            pos_mask,
            torch.log(mil_weights.clamp(min=1e-12)),
            torch.full_like(mil_weights, -1e9),
        )
        sent_log_probs = torch.logsumexp(
            log_mil_weights.unsqueeze(-1) + token_sent_log_probs, dim=2
        )  # (B, A, 3)
        sent_log_probs = F.log_softmax(sent_log_probs, dim=-1)

        joint_log_probs = combine_aspect_sentiment_log_probs(aspect_logits, sent_log_probs)
        loss = compute_absa_loss(joint_log_probs, labels) if labels is not None else None

        return {
            "joint_log_probs": joint_log_probs,
            "aspect_logits": aspect_logits,
            "sent_log_probs": sent_log_probs,
            "mil_weights": mil_weights,
            "token_sent_log_probs": token_sent_log_probs,
            "loss": loss,
        }


class BiLSTMModel(nn.Module):
    """BiLSTM — Mô hình Deep Learning cơ bản train từ đầu (2-layer BiLSTM + Attention Pooling)."""

    def __init__(
        self,
        vocab_size: int,
        pad_token_id: int = 1,
        num_aspects: int = len(ASPECTS),
        embed_dim: int = 256,
        d_model: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_aspects = num_aspects
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_token_id)
        self.embed_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=d_model,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn_score = nn.Linear(2 * d_model, 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * d_model, num_aspects * 4)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        if (attention_mask.sum(dim=-1) == 0).any():
            raise ValueError("attention_mask có mẫu toàn 0 (không có token hợp lệ).")
        bsz, seq_len = input_ids.shape
        emb = self.embed_dropout(self.embedding(input_ids))  # (B, L, E)

        # Dùng pack_padded_sequence để BiLSTM không bị ảnh hưởng bởi padding ở chiều ngược
        lengths = attention_mask.sum(dim=-1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=seq_len
        )  # (B, L, 2*D)

        attn_scores = self.attn_score(lstm_out).squeeze(-1).float()  # (B, L)
        attn_scores = attn_scores.masked_fill(attention_mask == 0, -1e9)
        attn_weights = F.softmax(attn_scores, dim=-1)  # (B, L)
        pooled = torch.bmm(attn_weights.unsqueeze(1), lstm_out.float()).squeeze(1)  # (B, 2*D)

        logits = self.classifier(
            self.dropout(pooled.to(self.classifier.weight.dtype))
        ).view(bsz, self.num_aspects, 4)  # (B, A, 4)
        joint_log_probs = F.log_softmax(logits.float(), dim=-1)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, 4), labels.reshape(-1))

        return {
            "logits": logits,
            "joint_log_probs": joint_log_probs,
            "attn_weights": attn_weights,
            "loss": loss,
        }


def build_model(
    model_type: str,
    backbone_name: str = DEFAULT_BACKBONE,
    backbone_revision: str | None = None,
    num_aspects: int = len(ASPECTS),
    d_model: int = 256,
    num_heads: int = 4,
    embed_dim: int = 256,
    num_layers: int = 2,
    vocab_size: int = 20481,
    pad_token_id: int = 1,
    dropout: float = 0.1,
    encoder_config=None,
) -> nn.Module:
    """Khởi tạo một trong 4 model: bilstm, m1, m3, m6."""
    key = model_type.lower()
    if key == "bilstm":
        return BiLSTMModel(
            vocab_size=vocab_size,
            pad_token_id=pad_token_id,
            num_aspects=num_aspects,
            embed_dim=embed_dim,
            d_model=d_model,
            num_layers=num_layers,
            dropout=dropout,
        )
    if key == "m1":
        return M1Model(
            backbone_name=backbone_name,
            backbone_revision=backbone_revision,
            num_aspects=num_aspects,
            dropout=dropout,
            encoder_config=encoder_config,
        )
    if key == "m3":
        return M3Model(
            backbone_name=backbone_name,
            backbone_revision=backbone_revision,
            num_aspects=num_aspects,
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            encoder_config=encoder_config,
        )
    if key == "m6":
        return M6Model(
            backbone_name=backbone_name,
            backbone_revision=backbone_revision,
            num_aspects=num_aspects,
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            encoder_config=encoder_config,
        )
    raise ValueError(
        f"model_type không hợp lệ: {model_type!r}. Chỉ hỗ trợ 'bilstm', 'm1', 'm3', 'm6'."
    )
