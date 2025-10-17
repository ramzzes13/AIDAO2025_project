from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 1000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class MultiHeadTransformer(nn.Module):
    def __init__(
        self,
        num_features: int,
        d_model: int,
        n_heads: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(num_features, d_model)
        self.positional_encoding = PositionalEncoding(d_model, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )

        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_feedforward // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x)
        x = self.positional_encoding(x)
        x = self.encoder(x)
        x = x[:, -1, :]
        return self.output_projection(x)



class EnhancedPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 2000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class EnhancedMultiHeadTransformer(nn.Module):
    def __init__(
        self,
        num_features: int,
        d_model: int = 512,           # увеличенный размер эмбеддингов
        n_heads: int = 8,
        num_layers: int = 8,          # больше слоев
        dim_feedforward: int = 2048,  # увеличенный hidden dimension
        dropout: float = 0.2,         # увеличенный дропаут
        use_layer_norm: bool = True,  # дополнительная нормализация
    ) -> None:
        super().__init__()
        
        self.input_projection = nn.Sequential(
            nn.Linear(num_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        self.positional_encoding = EnhancedPositionalEncoding(d_model, dropout)

        # Создаем более глубокий энкодер
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,  # Pre-norm архитектура для стабильности
        )

        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Улучшенный выходной слой с промежуточными слоями
        self.output_projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_feedforward // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 2, dim_feedforward // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 4, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x)
        x = self.positional_encoding(x)
        x = self.encoder(x)
        x = x[:, -1, :]  # берем последний временной шаг
        return self.output_projection(x)

class AdvancedMultiHeadTransformer(nn.Module):
    def __init__(
        self,
        num_features: int,
        d_model: int = 512,
        n_heads: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.2,
    ):
        super().__init__()
        
        # Более эффективная проекция
        self.input_projection = nn.Sequential(
            nn.Linear(num_features, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        
        self.positional_encoding = PositionalEncoding(d_model, dropout)
        
        # Transformer с оптимизациями
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,  # Pre-LN для стабильности и скорости
        )
        
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Оптимизированный выходной блок
        self.output_projection = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),  # Упростили - убрали промежуточные слои для скорости
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_projection(x)
        x = self.positional_encoding(x)
        x = self.encoder(x)
        x = x[:, -1, :]  # берем последний временной шаг
        return self.output_projection(x)

class AdvancedPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 2000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * 
            (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(max_len, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)

class H100MultiHeadTransformer(nn.Module):
    def __init__(
        self,
        num_features: int,
        d_model: int = 1024,        # Увеличили в 2x
        n_heads: int = 16,          # Больше голов внимания
        num_layers: int = 12,       # Глубокая архитектура
        dim_feedforward: int = 4096, # Больший FFN
        dropout: float = 0.1,
        use_flash_attention: bool = True,
        use_conv_projection: bool = True,
    ):
        super().__init__()
        
        self.d_model = d_model
        self.use_conv_projection = use_conv_projection
        self.use_flash_attention = use_flash_attention
        
        # Улучшенная проекция с residual connections
        if use_conv_projection:
            self.conv_projection = nn.Sequential(
                nn.Conv1d(num_features, d_model//4, kernel_size=5, padding=2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Conv1d(d_model//4, d_model//2, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.linear_projection = nn.Sequential(
                nn.Linear(num_features, d_model//2),
                nn.LayerNorm(d_model//2),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            projection_output_dim = d_model
        else:
            self.linear_projection = nn.Sequential(
                nn.Linear(num_features, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            projection_output_dim = d_model
        
        self.positional_encoding = AdvancedPositionalEncoding(projection_output_dim, dropout)
        
        # Создаем глубокий трансформер с разными вариантами внимания
        encoder_layers = []
        for i in range(num_layers):
            # Используем разные размеры FFN для разных слоев (sandwich pattern)
            if i % 3 == 0:
                layer_ffn_dim = dim_feedforward * 2  # Больший FFN каждый 3-й слой
            else:
                layer_ffn_dim = dim_feedforward
                
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=projection_output_dim,
                nhead=n_heads,
                dim_feedforward=layer_ffn_dim,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
                norm_first=True,
            )
            encoder_layers.append(encoder_layer)
        
        self.encoder = nn.ModuleList(encoder_layers)
        
        # Добавляем LayerNorm между слоями для стабильности
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(projection_output_dim) for _ in range(num_layers - 1)
        ])
        
        # Улучшенный выходной блок с residual connections
        self.output_projection = nn.Sequential(
            nn.LayerNorm(projection_output_dim),
            nn.Linear(projection_output_dim, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, dim_feedforward // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 2, dim_feedforward // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 4, 1),
        )
        
        # Инициализация весов для глубокой сети
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.constant_(module.bias, 0)
            torch.nn.init.constant_(module.weight, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Комбинируем проекции
        if self.use_conv_projection:
            conv_out = self.conv_projection(x.transpose(1, 2)).transpose(1, 2)
            linear_out = self.linear_projection(x)
            x = torch.cat([conv_out, linear_out], dim=-1)
        else:
            x = self.linear_projection(x)
            
        x = self.positional_encoding(x)
        
        # Пропускаем через все слои с residual connections
        for i, layer in enumerate(self.encoder):
            residual = x
            x = layer(x)
            if i < len(self.layer_norms):
                x = self.layer_norms[i](x + residual)
            else:
                x = x + residual
        
        x = x[:, -1, :]  # берем последний временной шаг
        return self.output_projection(x)   
