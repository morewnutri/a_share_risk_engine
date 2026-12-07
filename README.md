## V2.4.1：板块结构反馈（研究层）

市场引擎保持V2.4指数规则、仓位限制和预警回测不变。新增读取板块V4输出 /content/a-share-mainline-results/market_structure_feedback.json，要求 schema_version=4.0、CLOSE_ONLY_CURRENT_UNIVERSE、预期完整交易日一致、生成时间有效、无开仓及仓位授权。报告显示板块扩散/收窄、防御轮动等研究观察；不把板块指数样本冒充全A个股广度，不自动修改仓位或实盘许可。首次运行市场时若尚无板块报告，显示缺失；运行板块后可再次运行市场显示同日反馈。可用环境变量 ASHARE_SECTOR_FEEDBACK 指定路径。新增反馈日期/授权检查合成测试及高对比度表格。

---

## V2.4（研究版）

- 保留 V2.3 作为同数据对照；新增 2/3/5 日多证据衰竭观察、广泛下跌压力以及风格分化不自动增仓规则。
- 每次输出最近20个完整交易日的新旧状态；120交易日固定规则对照以未来5日内至少两个指数收盘下跌2倍前序ATR为独立风险标签。末尾未成熟样本排除；重叠窗口不独立，不是样本外交易收益回测。
- 盘中仍须满足既有时间戳门槛；历史计算后发布前再次检查时效与会话，失效则冻结。尚未接入真实全市场广度和独立板块持续性，绝不产生正式开仓授权。
- 运行：继续使用现有 V2.3 Colab 拉取入口（自动更新 main）；先执行 `python market_regime_v2.py --self-test`。新阈值是待样本外验证的研究假设。


---

# V2.3 结构化报告与20交易日回放（实验版）

推荐在 Google Colab 将 [colab_market_regime.py](colab_market_regime.py) 全部复制到一个单元格运行。它自动更新 main、复用独立虚拟环境、执行并显示 self-test，最后直接渲染完整 HTML 表格。计算函数源码默认展开，不需要另外设置开关。无需 Google Drive。旧宏观诊断可选 RUN_LEGACY=True，默认关闭。

运行：
```bash
python market_regime_v2.py --self-test
python market_regime_v2.py
```

输出：
- output/market_regime.json：全部逐指数数据、决策条件、20日回放。
- output/market_regime_report.html：中文结构化表格及实际计算函数源码。
- output/market_regime_replay_20d.csv：最近20个完整交易日的收盘状态、趋势、风险证据及仓位变化。
- output/market_regime_calculation_source.py.txt：实际核心计算函数源码。
- output/market_regime_console.log：Colab runner 捕获的完整控制台日志。

回放复用本次历史数据，对每个历史交易日先截断数据再计算同一套分类和战略仓位规则。不会引入之后日期的收盘或当前盘中价格，不额外访问20轮行情接口。即使盘中分钟行情失败，已取得的历史仍可用于回放；历史不足的日期标记 DATA_FREEZE。回放用当前下载的历史数据重建，不保证供应商数据为历史时点原始版本；不是实际运行日志、盘中回测或收益回测。收盘信号需待行情发布后才能使用。仍然未验证全市场宽度、板块持续性和实盘执行；正式开仓授权关闭。策略阈值未改变，MA5/10仅展示。

# V2.2.1 计算规则与决策审计

每次正常运行自动打印中文计算规则、逐指数原始指标与条件真假、前序整理平台支撑/压力和实际破位阈值、按优先级排列的决策路径，以及战略/战术/最终仓位上限。原有策略条件与仓位参数不变。完整明细也保存在 output/market_regime.json 的 index_features、rule_inputs、decision_trace 等字段。

无需联网获取行情即可查看规则或实际计算函数源码：

```bash
python market_regime_v2.py --show-rules
python market_regime_v2.py --show-rule-source
```

规则表与分类共用实际执行顺序，首个满足的规则生效；打印中的小数可能四舍五入，判断使用未舍入值。旧外部评分仍仅供诊断。

# V2.2 数据源修复（实验版）

Colab 新版推荐直接运行 `python market_regime_v2.py`，不再默认执行旧外部评分。也可以运行 `python a_share_risk_engine.py --regime-only`。首次运行前执行 `python market_regime_v2.py --self-test`。无需 Drive。

- 日线优先 BaoStock（真实成交额）；失败后回退 Sina/Yahoo（成交量代理），要求完整 OHLC、正值成交活跃度和预期交易日。来源与口径记录在 source_diagnostics，不混拼两种成交口径。
- 盘中优先新浪分钟数据，兼容新旧 API 名称；校验交易日、时间和跨指数同步。免费分钟接口可能不可用，失败时 DATA_FREEZE，不用昨日数据冒充实时。
- 默认不访问东方财富行情。恢复后可显式设置 ASHARE_ENABLE_EASTMONEY=1。开启不保证可用。
- 旧评分为可选研究诊断，不覆盖新版结论。全市场宽度、真实板块持续性及历史回测尚未完成；正式开仓授权始终为 false。
- requirements 已限制 NumPy <2.5、python-dateutil <3。建议隔离环境，不要在 Colab 内核原地升级。

# A股市场环境 V2.1（实验版）

原 Colab 一键运行脚本无需改动、无需挂载 Drive。原入口 `python a_share_risk_engine.py` 会先生成新模型 `output/market_regime.json`，再输出旧外部风险诊断。旧 buy/sell 分及动作不是新模型交易许可。也可单独运行：

```bash
python market_regime_v2.py --self-test
python market_regime_v2.py
```

新模型使用上海交易日历及北京时间自动区分盘前、盘中、午休、收盘待确认、盘后和非交易日。盘中验证三个指数分钟K线时间（180秒上限、跨指数同步120秒）；历史缺失则冻结。日线只验证预期交易日及OHLC完整性，不保证供应商最终确认。使用完成日线识别2/3日反弹停滞、量价、收盘位置，并检查整理区间破位/突破及大小盘背离；月线MACD仅限制仓位上限。盘中不使用未完成全天成交额。默认研究上限30%。

**限制：** 当前为指数级原型，尚未验证真实全市场宽度、行业持续性、账户风控或实盘数据延迟；`allow_new_position` 恒为 false，`market_allows_new_risk` 仅代表指数层条件。风格分化不是板块轮动确认。参数未经回测。无状态运行不能复原历史盘中仓位调整，也没有实现跨运行熔断状态机。旧模块历史缓存和时效性限制仍存在，不能用旧输出覆盖新模型判断。分钟接口可用性需在 Colab 验证。

---

# A股多因子外部风险评分引擎

## 安装

```bash
python -m pip install -r requirements.txt
```

Graphviz PNG 可视化还需要系统安装 Graphviz；没有也没关系，程序仍输出 `output/decision_tree.dot`。

## FRED API KEY（可选）

程序通过 FRED 官方 API 获取：
- DGS10：美国10Y国债收益率
- DFII10：美国10Y实际利率
- DGS2：美国2Y国债收益率
- BAMLH0A0HYM2：美国高收益债OAS
- DFF：有效联邦基金利率

macOS/Linux:
```bash
export FRED_API_KEY="你的key"
```

Windows PowerShell:
```powershell
$env:FRED_API_KEY="你的key"
```

未设置时程序自动回退到 FRED 官方公开 CSV（不需要 Key）；若公开端点也不可用，才会标记缺失并降低置信度，不会补假数据。

## 运行

```bash
python a_share_risk_engine.py
```

输出：
- `output/latest_score.json`
- `output/factor_report.csv`
- `output/feature_snapshot.csv`
- `output/monthly_macd_alerts.csv`
- `output/monthly_macd_alerts.json`
- `output/data_source_health.csv`（每个序列的来源链、样本数、首末日期和过期状态）
- `output/decision_tree.dot`
- `output/decision_tree.png`（Graphviz可用时）
- `state/a_market_snapshot.csv`
- `state/series_cache/*.csv`（成功数据的本地缓存）

## 数据源与回退链（关键因子）

- A股指数/成交额：`AKShare:stock_zh_index_daily_em` 为主，`AKShare:index_zh_a_hist` 为接口级回退，`baostock:query_history_k_data_plus` 独立拉取并补齐缺失日期
- A股横截面宽度：优先 `AKShare:stock_zh_a_spot_em`，失败时回退 `AKShare:stock_zh_a_spot`
- A股 freshness 和横截面快照日期：使用 `exchange-calendars` 的上交所（XSHG）真实交易日历；依赖不可用时回退到工作日口径
- 海外市场/汇率/商品：`yfinance`，并对 HSTECH/A50 使用多 ticker 回退链
- 美债/信用/Fed：优先 `FRED API`；未配置 `FRED_API_KEY` 时自动使用 `FRED public CSV`
- 所有成功序列都会落入 `state/series_cache`；下次先加载缓存，再由实时源覆盖同日值。短暂断网或单个接口失效不会把历史清空

注意：Baostock 很适合补 A 股指数日线，但不能替代实时全市场横截面，也不能提供 FRED 的实际利率/信用利差。因此这里采用按数据类型拆分的多源链，而不是把所有数据强行换成一个源。

程序会区分：
- `missing`：数据缺失（无值）
- `stale`：数据存在但超出最大允许滞后天数（会告警、降低置信度，并从评分/共振中排除）

## 月线 MACD 实时预警与因子化评分

监控指数：上证指数、沪深300、中证1000、创业板指、科创50。

MACD 使用标准月线参数 `12/26/9`。最后一根月线不是等到月末才生成，而是每天用当月最新收盘价更新，因此盘中月份一旦出现实时死叉就会立即识别。每次运行还会计算：

- `gap = DIF - DEA`
- 本月每天的 gap 收窄斜率
- 按当前斜率估计的死叉交易日数
- 令本月 `DIF = DEA` 的临界收盘价
- 当前价格距离临界价的百分比

告警级别：

- `DEATH_CROSS_LIVE`：本月未收盘，但实时月线已死叉
- `DEATH_CROSS_CONFIRMED`：最近已完成月线确认死叉
- `PRE_DEATH_CROSS_CRITICAL`：尚未死叉，但预计不超过 5 个交易日、距离临界价不超过 2.5%，或正差已收窄至少 75%
- `PRE_DEATH_CROSS_WARNING`：预计不超过 15 个交易日、距离临界价不超过 6%，或正差已收窄至少 45%
- `WATCH`：正差正在收窄
- `GOLDEN_CROSS_LIVE`：本月未收盘，但实时月线已金叉
- `GOLDEN_CROSS_CONFIRMED`：最近已完成月线确认金叉
- `BULLISH`：金叉后/多头扩张区间
- `BEARISH`：死叉后的空头区间
- `BEARISH_RECOVERING`：DIF 仍低于 DEA，但负差较上月收窄，空头结构正在修复
- `SAFE`：暂未临近死叉，也未形成更强多头扩张

这些月线 MACD 告警不会直接变成顶层 `SELL` / `RISK_OFF` 指令，而是先转成标准风险因子并进入总分：

- 上证：权重 `8.0`
- 沪深300：权重 `4.0`
- 中证1000 / 创业板 / 科创50：各 `2.0`

信号映射（`+` 为增风险，`-` 为降风险）：

- `DEATH_CROSS_CONFIRMED`=`+1.00`
- `DEATH_CROSS_LIVE`=`+0.80`
- `BEARISH`=`+0.55`
- `BEARISH_RECOVERING`=`+0.20`
- `PRE_DEATH_CROSS_CRITICAL`=`+0.50`
- `PRE_DEATH_CROSS_WARNING`=`+0.30`
- `WATCH`=`+0.10`
- `SAFE`=`0.00`
- `BULLISH`=`-0.20`
- `GOLDEN_CROSS_LIVE`=`-0.50`
- `GOLDEN_CROSS_CONFIRMED`=`-0.75`

若月线 MACD 数据缺失/历史不足，则该因子记为 missing；若数据 stale，则记为 stale 因子并完全排除，不参与评分或共振。

要做到“及时”，程序仍需在每个交易日收盘后运行一次；算法提前预警不能替代调度器。Windows 任务计划程序或 CI 定时任务均可执行：

```bash
python a_share_risk_engine.py
```

## 评分逻辑

每个因子映射为：
- -1：偏多
- 0：中性
- +1：偏空

核心不仅看绝对值，也看：
- 1日/5日/20日收益率
- 美债5日/20日bp变化
- 60日z-score
- 20日线性斜率
- A股全市场成交额/MA20
- 沪深300/中证1000/创业板/科创50各自成交额相对MA20
- 跌停股占全部A股比例、强弱扩散差
- A股上涨家数比例
- 多市场共振
- 核心A股指数的月线 MACD 因子与多指数共振

综合动作分层：

- `sell >= 75`：`RISK_OFF / 显著降低仓位`
- `68 <= sell < 75`：`REDUCE / 偏卖出`
- 其余动作继续结合买入分、市场宽度和数据置信度判断

## 第一次运行

`A股成交额 / MA20` 依赖程序自己逐日保存 `state/a_market_snapshot.csv`。  
历史不足时该项会明确标记缺失，不会伪造。

## 可选手工数据

```bash
python a_share_risk_engine.py --make-manual-template
```

支持补充：
- ETF_FLOW_5D_BN
- IF_BASIS_PCT
- IC_BASIS_PCT
- IM_BASIS_PCT

可选手工数据若暂时没有，请保留为 `null`，程序会跳过，不会把 `0` 当成真实中性值。

## 重要

当前阈值是研究用初始值。实盘前应对 2015~现在做 walk-forward 回测并重新校准权重/阈值。
