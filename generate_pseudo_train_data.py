import os
import json
import math
import csv
from datetime import datetime, timedelta

root = "/attached/remote-home2/lny/mine/Aurora-main/train_data/dataset1"
csv_dir = os.path.join(root, "image")
json_dir = os.path.join(root, "text")

os.makedirs(csv_dir, exist_ok=True)
os.makedirs(json_dir, exist_ok=True)

def write_series(name, mode="sin", n=256):
    start = datetime(2024, 1, 1)
    csv_path = os.path.join(csv_dir, f"{name}.csv")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "value"])   # 除了 date，只保留 1 个数值列最稳
        for i in range(n):
            dt = start + timedelta(days=i)
            if mode == "sin":
                value = 1.2 * math.sin(i / 7.0) + 0.01 * i
            elif mode == "cos":
                value = 0.8 * math.cos(i / 9.0) + 0.005 * i
            elif mode == "mix":
                value = math.sin(i / 5.0) + 0.5 * math.cos(i / 11.0) + 0.003 * i
            else:
                value = 0.01 * i
            writer.writerow([dt.strftime("%Y-%m-%d"), round(value, 6)])

    # 训练代码按 text_list[text_id]["text"] 取文本
    # 数据量不大，1 条文本就够先跑通
    json_path = os.path.join(json_dir, f"{name}.json")
    texts = [
        {
            "text": f"This is a synthetic training sample named {name}. "
                    f"It is a toy time series used only to verify that Aurora training can run end-to-end."
        }
    ]
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False, indent=2)

    print("Wrote:", csv_path)
    print("Wrote:", json_path)

write_series("toy_a", mode="sin", n=256)
write_series("toy_b", mode="cos", n=256)
write_series("toy_c", mode="mix", n=256)

print("\nDone.")