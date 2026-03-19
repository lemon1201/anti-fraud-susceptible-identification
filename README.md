# anti-fraud-susceptible-identification

易感人群识别系统（电信诈骗方向）- 项目3

## 重构后的三段式架构

### 1) 涉诈 URL 识别
- 输入：域名物理特征（whois、分段、结构）+ 页面文本
- 特征：`physical_features + text_features(TF-IDF/BERT 置信度占位)`
- 输出：`is_fraud / fraud_type / risk_score`
- 命中阈值后自动入 URL 黑库

### 2) 涉诈 APP 识别
- 输入：拆包/权限/行为标志 + 应用文本
- 特征：`physical_features + text_features(TF-IDF/BERT 置信度占位)`
- 输出：`is_fraud / fraud_type / risk_score`
- 命中阈值后自动入 APP 黑库

### 3) 易感人群识别（用户侧）
- 输入：年龄、教育、号龄、通话时长、URL点击、涉诈APP安装等
- 输出：`susceptible_score + risk_level(low/medium/high)`

## 目录
- `src/afsi/features/`：URL/APP/USER 特征抽取
- `src/afsi/pipeline/`：三条业务 pipeline
- `src/afsi/storage/`：黑库存储
- `src/afsi/api/`：统一 API

## 快速启动
```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
python -m uvicorn afsi.api.app:app --reload --app-dir src --port 8020
```

访问：`http://127.0.0.1:8020/docs`

## API
- `POST /url/predict`
- `POST /app/predict`
- `POST /user/susceptibility/predict`
- `GET /blacklist/url`
- `GET /blacklist/app`

## 训练脚本（TF-IDF + BERT + RF）
```bash
# URL 模型训练
python scripts/train_url_model.py --data data/seed/url_train_sample.csv --out artifacts/url --bert-model bert-base-chinese

# APP 模型训练
python scripts/train_app_model.py --data data/seed/app_train_sample.csv --out artifacts/app --bert-model bert-base-chinese
```

## 推理脚本
```bash
python scripts/predict_url.py --model-dir artifacts/url --url "http://198.12.1.1/login" --text "中奖返利联系客服" --whois-age-days 5 --domain-segments 4 --has-ip-in-domain 1

python scripts/predict_app.py --model-dir artifacts/app --package-name "com.loan.fast" --text "极速贷款秒批到账" --permissions "READ_SMS|READ_CONTACTS|RECORD_AUDIO" --behavior-flags "domain-new|short-url"
```

> 说明：`/url/predict` 与 `/app/predict` 会优先加载 `artifacts/` 中训练好的模型；若模型不存在则自动走规则兜底。
