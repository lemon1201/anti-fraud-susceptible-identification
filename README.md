# anti-fraud-susceptible-identification

易感人群识别系统（电信诈骗方向）- 项目3

## 目标
面向运营商/监管场景，基于用户行为与文本信号识别高风险易感人群，用于反诈预警与分层触达。

## 核心流程
1. 新任务分类（反诈识别场景）
2. 召回已审核相近案例
3. 提取模块（标注、URL识别、APP识别、风险评分）
4. AHP风格加权筛选最适配模块
5. 风险评分输出（可用于黑名单/触达策略）

## 快速启动
```bash
python -m venv .venv
. .venv/Scripts/activate
pip install -r requirements.txt
python -m uvicorn afsi.api.app:app --reload --app-dir src --port 8020
```

访问：`http://127.0.0.1:8020/docs`

## 关键接口
- `POST /pipeline/run`：完整流程（分类→召回→提取→AHP筛选）
- `POST /risk/score`：对单用户样本打风险分
- `POST /classify-task`
- `POST /retrieve-cases`
- `POST /select-modules`

## 示例请求（/risk/score）
```json
{
  "user_id": "u-001",
  "url_text": "兼职刷单返利，点击短链接领取奖金",
  "app_desc": "极速贷款，秒批到账",
  "permission_flags": ["READ_SMS", "READ_CONTACTS", "RECORD_AUDIO"],
  "behavior_flags": ["short-url", "domain-new"]
}
```
