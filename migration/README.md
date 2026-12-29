# migration/ — 临时迁移目录

**这个目录是临时的**。作用只有一件事：把旧 `ETF_Agent` 的数据搬到本项目，并做校验与标注。

项目跑通、数据确认无误后，**整个目录可以直接删除**，不影响运行。

## 用法

```bash
# 1) 只看不改：检查源库、列出将要迁移的表和行数
python migration/migrate_etf_data.py --dry-run

# 2) 正式迁移（先做快照，再导出，再校验，最后写 manifest.json）
python migration/migrate_etf_data.py

# 3) 只校验（迁移完想再确认一遍）
python migration/migrate_etf_data.py --validate-only
```

## 产物

| 文件 | 说明 |
|---|---|
| `../data/raw/policy_snapshot.db` | 只含选定表的 SQLite 快照 |
| `../data/market.duckdb` | 行情/资金流等数值数据 |
| `manifest.json` | **标注 + 校验结果**：每张表的来源、行数、日期范围、字段、用途、优先级 |

## 安全保证

- 源库 **只读打开**（`mode=ro`），不会写 `ETF_Agent` 任何东西
- 复制前用 `VACUUM INTO` 做快照，规避 WAL 导致的半写状态
- 每一步都做行数比对，对不上直接非零退出
