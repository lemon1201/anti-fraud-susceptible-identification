# anti-fraud-susceptible-identification

易感人群识别系统（电信诈骗方向）- 项目3

## 三段式在线识别

### 1) 涉诈 URL 识别
- 输入：whois/域名结构（物理特征）+ 页面文本
- 推理：TF-IDF 分支 + BERT 分支 + RF 融合
- 输出：`is_fraud / fraud_type / risk_score`
- 命中阈值后自动入 URL 黑库

### 2) 涉诈 APP 识别
- 输入：拆包权限/行为（物理特征）+ 文本
- 推理：TF-IDF 分支 + BERT 分支 + RF 融合
- 输出：`is_fraud / fraud_type / risk_score`
- 命中阈值后自动入 APP 黑库

### 3) 易感人群识别（用户侧）
- 输入：年龄、教育、号龄、通话时长、URL点击、涉诈APP安装
- 输出：`susceptible_score + risk_level(low/medium/high)`

## 目录
- `src/afsi/data_processing/`：ETL（清洗、切分）
- `src/afsi/training/`：BERT 训练、融合训练
- `src/afsi/inference/`：融合推理
- `src/afsi/features/`：在线特征抽取
- `src/afsi/pipeline/`：URL/APP/USER 三条业务 pipeline
- `src/afsi/storage/`：黑库存储
- `src/afsi/api/`：统一 API

## 快速启动 API
```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
python -m uvicorn afsi.api.app:app --reload --app-dir src --port 8020
```

访问：`http://127.0.0.1:8020/docs`

## 全链路训练（重点）

### Step 1. 构建训练数据集（ETL）
```bash
python scripts/build_url_dataset.py --raw data/seed/url_train_sample.csv --out data/processed/url
python scripts/build_app_dataset.py --raw data/seed/app_train_sample.csv --out data/processed/app
```
输出：`train.csv / val.csv / test.csv`

### Step 2. 训练 BERT 文本分类器（URL）
```bash
python scripts/train_bert_text_cls.py \
  --train data/processed/url/train.csv \
  --val data/processed/url/val.csv \
  --text-col page_text \
  --label-col label \
  --model-name bert-base-chinese \
  --epochs 2 \
  --batch-size 8 \
  --lr 2e-5 \
  --out artifacts/bert_url
```

### Step 3. 训练 BERT 文本分类器（APP）
```bash
python scripts/train_bert_text_cls.py \
  --train data/processed/app/train.csv \
  --val data/processed/app/val.csv \
  --text-col app_text \
  --label-col label \
  --model-name bert-base-chinese \
  --epochs 2 \
  --batch-size 8 \
  --lr 2e-5 \
  --out artifacts/bert_app
```

### Step 4. 训练融合模型（TF-IDF + BERT 概率 + RF）
```bash
python scripts/train_url_fusion.py --data-dir data/processed/url --bert-model-dir artifacts/bert_url --out artifacts/url
python scripts/train_app_fusion.py --data-dir data/processed/app --bert-model-dir artifacts/bert_app --out artifacts/app
```

## 离线推理脚本
```bash
python scripts/predict_url.py --model-dir artifacts/url --url "http://198.12.1.1/login" --text "中奖返利联系客服" --whois-age-days 5 --domain-segments 4 --has-ip-in-domain 1

python scripts/predict_app.py --model-dir artifacts/app --package-name "com.loan.fast" --text "极速贷款秒批到账" --permissions "READ_SMS|READ_CONTACTS|RECORD_AUDIO" --behavior-flags "domain-new|short-url"
```

## 在线 API
- `POST /url/predict`
- `POST /app/predict`
- `POST /user/susceptibility/predict`
- `GET /blacklist/url`
- `GET /blacklist/app`

> 说明：URL/APP API 会优先读取 `artifacts/url` 与 `artifacts/app` 融合模型；模型不存在时自动规则兜底。
