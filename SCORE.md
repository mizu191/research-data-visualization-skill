# v4 候选版状态

- code_version: 4.0.0
- official_status: not yet submitted
- official_score: pending; no score is claimed in this bundle
- compatibility_baseline: v2 attempt 172754, 77.6667/100
- other_archive: v1 attempt 165191, 70/100; v3 attempt 172997, 76.6667/100
- archives: preserved separately; no archive was overwritten

## 本地验收

- 完整回归连续三轮：111/111、111/111、111/111，退出码均为 0。
- 真实 Iris 与 UCI Wine SQLite：各三个独立进程，六份结果均为 complete，并通过结构与出版文件验证。
- 跨轮比较 36 个 PDF/PNG/SVG，SHA-256 均一致；六份 artifact manifest 的路径、字节数和哈希全部复核通过。
- SQLite 查询契约、同目录与搬迁重放、未知列拒绝、缺失堆叠组件和重定位路径隔离均有定向回归。
- Concrete 官方材料为本地无法读取的旧式 XLS；未声称完成该真实文件验证，也未加入新的读取依赖。

若本次正式得分低于 v2，后续应回到 `archive/v2_score77.6667/` 比较高评分基线，保留有精确测试支撑的修复，不回滚为未经验证的整体旧行为。
