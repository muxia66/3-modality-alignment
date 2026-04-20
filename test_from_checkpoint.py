import os
import json
import math
import random
import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from aurora.modeling_aurora import AuroraForPrediction
from utils.pretrain_dataset import generate_pretrain_dataset
from utils.log_util import log_in_local_rank_0


def setup_seed(seed: int = 5252):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collate_fn(batch):
    output = {}
    keys = batch[0].keys()

    for k in keys:
        vals = [item[k] for item in batch]

        if torch.is_tensor(vals[0]):
            output[k] = torch.stack(vals, dim=0)
        elif isinstance(vals[0], np.ndarray):
            output[k] = torch.from_numpy(np.stack(vals, axis=0))
        else:
            output[k] = torch.tensor(vals)

    return output


def parse_args():
    parser = argparse.ArgumentParser(description='Aurora test from checkpoint')

    parser.add_argument('--data_path', type=str, required=True,
                        help='test data path')
    parser.add_argument('--model_path', type=str, required=True,
                        help='checkpoint path')
    parser.add_argument('--output_path', type=str, required=True,
                        help='directory to save test results')

    parser.add_argument('--seq_len', type=int, default=30)
    parser.add_argument('--pred_len', type=int, default=30)

    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--dataloader_num_workers', type=int, default=0)

    parser.add_argument('--precision', choices=['bf16', 'fp16', 'fp32'], type=str, default='fp32')
    parser.add_argument('--attn_implementation', type=str, default='eager')
    parser.add_argument('--seed', type=int, default=5252)
    parser.add_argument('--num_samples', type=int, default=1,
                        help='number of generated samples for inference; use 1 for MAE/RMSE')

    return parser.parse_args()


def load_model(model_path: str, precision: str = 'fp32', attn_implementation: str = 'eager'):
    if precision == 'bf16':
        torch_dtype = torch.bfloat16
    elif precision == 'fp16':
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32

    model = AuroraForPrediction.from_pretrained(
        model_path,
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation
    )
    return model.cuda(), torch_dtype


def save_test_results(output_path, metrics):
    os.makedirs(output_path, exist_ok=True)
    save_path = os.path.join(output_path, 'test_metrics.json')
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f'[INFO] Saved test metrics to {save_path}')


def get_autocast_dtype(precision: str):
    if precision == 'bf16':
        return torch.bfloat16
    if precision == 'fp16':
        return torch.float16
    return None


def forward_for_loss(model, batch, precision: str):
    """
    按源码逻辑：
    - 传 labels
    - 返回 outputs.loss
    """
    autocast_dtype = get_autocast_dtype(precision)

    kwargs = {
        'input_ids': batch['input_ids'],
        'text_input_ids': batch['text_input_ids'],
        'text_attention_mask': batch['text_attention_mask'],
        'text_token_type_ids': batch['text_token_type_ids'],
        'labels': batch['labels'],
    }

    if autocast_dtype is None:
        outputs = model(**kwargs)
    else:
        with torch.autocast(device_type='cuda', dtype=autocast_dtype):
            outputs = model(**kwargs)

    if outputs.loss is None:
        raise ValueError('outputs.loss is None when computing test loss.')

    return outputs.loss


def forward_for_prediction(model, batch, pred_len: int, num_samples: int, precision: str):
    """
    按源码逻辑：
    - 不传 labels
    - 传 max_output_length / num_samples
    - 返回 outputs.logits == predictions
    形状为 [B, num_samples, pred_len]
    """
    autocast_dtype = get_autocast_dtype(precision)

    kwargs = {
        'input_ids': batch['input_ids'],
        'text_input_ids': batch['text_input_ids'],
        'text_attention_mask': batch['text_attention_mask'],
        'text_token_type_ids': batch['text_token_type_ids'],
        'max_output_length': pred_len,
        'num_samples': num_samples,
    }

    if autocast_dtype is None:
        outputs = model(**kwargs)
    else:
        with torch.autocast(device_type='cuda', dtype=autocast_dtype):
            outputs = model(**kwargs)

    preds = outputs.logits
    if preds is None:
        raise ValueError('outputs.logits is None when computing predictions.')

    return preds


def test_model(args):
    setup_seed(args.seed)
    os.makedirs(args.output_path, exist_ok=True)

    log_in_local_rank_0(f'Loading test dataset from: {args.data_path}')
    test_dataset = generate_pretrain_dataset(args.data_path, args.seq_len, args.pred_len)
    log_in_local_rank_0(f'Test dataset size: {len(test_dataset)}')

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.dataloader_num_workers,
        drop_last=False,
        collate_fn=collate_fn
    )

    model, torch_dtype = load_model(
        model_path=args.model_path,
        precision=args.precision,
        attn_implementation=args.attn_implementation
    )
    model.eval()

    log_in_local_rank_0(f'Loaded model from: {args.model_path}')
    log_in_local_rank_0(f'Using precision: {args.precision} ({torch_dtype})')

    total_loss = 0.0
    total_batches = 0

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Testing'):
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}

            # 1) test loss
            loss = forward_for_loss(model, batch, args.precision)
            total_loss += float(loss.item())
            total_batches += 1

            # 2) prediction for MAE / RMSE
            preds = forward_for_prediction(
                model=model,
                batch=batch,
                pred_len=args.pred_len,
                num_samples=args.num_samples,
                precision=args.precision
            )

            # outputs.logits shape: [B, num_samples, pred_len]
            # 通常 num_samples=1，这里压成 [B, pred_len]
            if preds.dim() != 3:
                raise ValueError(f'Expected predictions shape [B, S, L], got {preds.shape}')

            if args.num_samples == 1:
                preds = preds.squeeze(1)  # [B, pred_len]
            else:
                # 多样本时先取均值再算 MAE/RMSE
                preds = preds.mean(dim=1)  # [B, pred_len]

            labels = batch['labels']
            if labels.dim() == 3:
                labels = labels.squeeze(-1)

            if preds.shape != labels.shape:
                raise ValueError(f'Prediction shape {preds.shape} does not match labels shape {labels.shape}')

            all_preds.append(preds.detach().float().cpu())
            all_labels.append(labels.detach().float().cpu())

    avg_test_loss = total_loss / max(total_batches, 1)

    preds = torch.cat(all_preds, dim=0).numpy()
    labels = torch.cat(all_labels, dim=0).numpy()

    mae = np.mean(np.abs(preds - labels))
    rmse = np.sqrt(np.mean((preds - labels) ** 2))

    metrics = {
        'model_path': args.model_path,
        'data_path': args.data_path,
        'seq_len': args.seq_len,
        'pred_len': args.pred_len,
        'batch_size': args.batch_size,
        'precision': args.precision,
        'num_samples': args.num_samples,
        'num_test_batches': total_batches,
        'avg_test_loss': float(avg_test_loss),
        'MAE': float(mae),
        'RMSE': float(rmse),
    }

    print('[RESULT] Test Metrics:')
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    save_test_results(args.output_path, metrics)


if __name__ == '__main__':
    args = parse_args()
    test_model(args)