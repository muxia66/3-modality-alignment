import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, ConcatDataset
from tqdm import tqdm
from transformers import BertTokenizer

# GLOBAL_TOKENIZER = BertTokenizer.from_pretrained(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "aurora", "bert_config"))


# '''
# HERE IS THE ENTRANCE!!!
# '''
# def generate_pretrain_dataset(data_dir, seq_len, pred_len):
#     time_path = os.path.join(data_dir, '/attached/remote-home2/lny/mine/Aurora-main/train_data/dataset1/image')  # change dir here
#     text_path = os.path.join(data_dir, '/attached/remote-home2/lny/mine/Aurora-main/train_data/dataset1/text')   # change dir here
#     files = os.listdir(time_path)
#     datasets = []
#     print('Loading Pretrain Datasets...')
#     for time_file in tqdm(files):
#         try:
#             if time_file.endswith('.csv'):
#                 text_file = os.path.splitext(time_file)[0] + '.json'
#             dataset = Aurora_Single_Dataset(os.path.join(time_path, time_file), os.path.join(text_path, text_file),
#                                             seq_len, pred_len)
#             if len(dataset) > 0:
#                 datasets.append(dataset)
#         except:
#             continue

#     pretrain_dataset = ConcatDataset(datasets)

#     return pretrain_dataset


# class Aurora_Single_Dataset(Dataset):

#     def __init__(self, root_path, text_root_path, seq_len, pred_len):
#         self.root_path = root_path
#         self.text_root_path = text_root_path
#         self.seq_len = seq_len
#         self.pred_len = pred_len
#         self.interval = 2000
#         self.max_length = 125

#         self.__read_data__()

#     def _tokenize(self, texts):
#         return GLOBAL_TOKENIZER(
#             texts,
#             padding='max_length',
#             truncation=True,
#             max_length=self.max_length,
#             return_tensors="pt"
#         )

#     def __read_data__(self):
#         self.scaler = StandardScaler()
#         raw_data = pd.read_csv(self.root_path)
#         data = raw_data.drop(columns='date').values.astype('float32')

#         scaled_data = self.scaler.fit_transform(data)
#         self.data = scaled_data

#         with open(self.text_root_path, 'r', encoding='utf-8') as file:
#             self.text_list = json.load(file)

#     def __getitem__(self, index):
#         x_begin = index
#         x_end = x_begin + self.seq_len

#         y_begin = x_end
#         y_end = y_begin + self.pred_len

#         seq_x = self.data[x_begin: x_end]
#         seq_y = self.data[y_begin: y_end]

#         text_id = index // self.interval
#         text = self.text_list[text_id]['text']
#         tokenized_text = self._tokenize(text)
#         text_input_ids = tokenized_text['input_ids'].squeeze(0)
#         text_attention_mask = tokenized_text['attention_mask'].squeeze(0)
#         text_token_type_ids = tokenized_text.get('token_type_ids', torch.zeros_like(text_input_ids)).squeeze(0)


#         return {
#             'input_ids': np.squeeze(seq_x, axis=-1),
#             'labels': np.squeeze(seq_y, axis=-1),
#             'text_input_ids': text_input_ids,
#             'text_attention_mask': text_attention_mask,
#             'text_token_type_ids': text_token_type_ids
#         }

#     def __len__(self):
#         return len(self.data) - self.seq_len - self.pred_len + 1

#     def invert_transform(self, data):
#         return self.scaler.inverse_transform(data)




GLOBAL_TOKENIZER = BertTokenizer.from_pretrained(
    os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "aurora",
        "bert_config"
    )
)


'''
HERE IS THE ENTRANCE!!!
'''
def generate_pretrain_dataset(data_dir, seq_len, pred_len):
    time_path = os.path.join(data_dir, 'TimeSeries')       
    text_path = os.path.join(data_dir, 'Text')             # dir here

    files = os.listdir(time_path)
    datasets = []
    print('Loading Pretrain Datasets...')

    for time_file in tqdm(files):
        try:
            if not time_file.endswith('.csv'):
                continue

            sample_name = os.path.splitext(time_file)[0]
            sample_text_dir = os.path.join(text_path, sample_name)

            dataset = Aurora_Single_Dataset(
                os.path.join(time_path, time_file),
                sample_text_dir,
                seq_len,
                pred_len
            )

            if len(dataset) > 0:
                datasets.append(dataset)
        except Exception as e:
            print(f'[WARN] skip {time_file}: {e}')
            continue

    pretrain_dataset = ConcatDataset(datasets)
    return pretrain_dataset


class Aurora_Single_Dataset(Dataset):

    def __init__(self, root_path, text_root_path, seq_len, pred_len):
        self.root_path = root_path
        self.text_root_path = text_root_path
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.interval = 2000
        self.max_length = 125

        self.__read_data__()

    def _tokenize(self, texts):
        return GLOBAL_TOKENIZER(
            texts,
            padding='max_length',
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

    def __read_data__(self):
        self.scaler_list = []
        self.samples = []

        raw_data = pd.read_csv(self.root_path)

        if 'timestamp' not in raw_data.columns:
            raise ValueError(f"'timestamp' column not found in {self.root_path}")

        # csv 中除 timestamp 外，每一列名就是一个 location_id
        location_ids = [str(col).strip() for col in raw_data.columns if col != 'timestamp']

        if not os.path.isdir(self.text_root_path):
            raise ValueError(f"text dir not found: {self.text_root_path}")

        # 读取该 sample 对应目录下所有 json，并建立 location_id -> json内容 映射
        json_files = [f for f in os.listdir(self.text_root_path) if f.endswith('.json')]
        json_map = {}

        for json_file in json_files:
            json_path = os.path.join(self.text_root_path, json_file)
            try:
                with open(json_path, 'r', encoding='utf-8') as file:
                    json_data = json.load(file)
                loc_id = str(json_data['location_id']).strip()
                json_map[loc_id] = json_data
            except Exception as e:
                print(f'[WARN] failed to load json {json_path}: {e}')
                continue

        for loc_id in location_ids:
            if loc_id not in json_map:
                print(f'[WARN] no matched json for location_id={loc_id} in {self.root_path}')
                continue

            json_data = json_map[loc_id]

            # 历史序列：取 csv 对应 location_id 列
            series_data = raw_data[loc_id].values.astype('float32')

            # 未来序列：取 json 中的 ground_truth.values
            gt_values = json_data.get('ground_truth', {}).get('values', None)
            if gt_values is None:
                print(f'[WARN] no ground_truth.values for location_id={loc_id} in {self.text_root_path}')
                continue

            gt_values = np.array(gt_values, dtype='float32')

            if len(series_data) < self.seq_len:
                print(f'[WARN] history too short for location_id={loc_id} in {self.root_path}')
                continue

            if len(gt_values) < self.pred_len:
                print(f'[WARN] future too short for location_id={loc_id} in {self.text_root_path}')
                continue

            # hist_data = series_data[:self.seq_len].reshape(-1, 1)
            # future_data = gt_values[:self.pred_len].reshape(-1, 1)

            # scaler = StandardScaler()
            # hist_scaled = scaler.fit_transform(hist_data) 
            # future_scaled = (future_data - scaler.mean_) / scaler.scale_      # 有归一化

            hist_data = series_data[:self.seq_len].reshape(-1, 1)
            future_data = gt_values[:self.pred_len].reshape(-1, 1)  

            scaler = StandardScaler()
            hist_scaled = scaler.fit_transform(hist_data)       # 没有归一化

            text = json_data.get('llm_text', '')
            if isinstance(text, str) and 'Generated:' in text:
                text = text.split('Generated:', 1)[1].strip()

            if not text:
                text = json_data.get('meta_text', '')     # 这里修改读取的字段是llm还是meta

            # self.samples.append({
            #     'input_ids': hist_scaled.astype('float32'),
            #     'labels': future_scaled.astype('float32'),
            #     'text': text,
            #     'scaler': scaler
            # })  # 有归一化

            self.samples.append({
                'input_ids': hist_scaled.astype('float32'),
                'labels': future_data.astype('float32'),   # here
                'text': text,
                'scaler': scaler
            })  # 没有归一化

        self.data = self.samples

    def __getitem__(self, index):
        item = self.data[index]

        seq_x = item['input_ids']
        seq_y = item['labels']

        text = item['text']
        tokenized_text = self._tokenize(text)
        text_input_ids = tokenized_text['input_ids'].squeeze(0)
        text_attention_mask = tokenized_text['attention_mask'].squeeze(0)
        text_token_type_ids = tokenized_text.get(
            'token_type_ids',
            torch.zeros_like(text_input_ids)
        ).squeeze(0)

        return {
            'input_ids': np.squeeze(seq_x, axis=-1),
            'labels': np.squeeze(seq_y, axis=-1),
            'text_input_ids': text_input_ids,
            'text_attention_mask': text_attention_mask,
            'text_token_type_ids': text_token_type_ids
        }

    def __len__(self):
        return len(self.data)

    def invert_transform(self, data, index=None):
        if index is None:
            raise ValueError("index must be provided for invert_transform in this dataset.")

        scaler = self.data[index]['scaler']
        return scaler.inverse_transform(data)