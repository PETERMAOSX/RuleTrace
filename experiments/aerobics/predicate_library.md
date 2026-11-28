# 谓词库 v1（规则编译的目标语言）

所有量都由 3D 姿态逐帧计算。左/右指**表演者自己的**左右。"地面/水平面"指世界水平面，"垂直线"指世界竖直方向。

## 信号（signal）
| 名称 | 参数 | 含义 | 取值 |
|---|---|---|---|
| `elev` | seg | 肢段与水平面的夹角，向上为正 | −90…+90° |
| `joint` | j | 关节内角，伸直 = 180° | 0…180° |
| `between` | segA, segB | 两肢段之间的夹角 | 0…180° |
| `dist` | pA, pB | 两点距离 ÷ 躯干长 | ≥0 |
| `shoulder_lift` | side | 该侧肩比另一侧高多少 ÷ 躯干长 | 实数 |
| `feet_sep` | — | 两踝距离 ÷ 两髋距离 | ≥0 |

- seg ∈ `L_upperarm, L_forearm, L_arm, R_upperarm, R_forearm, R_arm, L_thigh, L_shank, R_thigh, R_shank`（`*_arm` 指肩到腕的整臂）
- j ∈ `L_elbow, R_elbow, L_knee, R_knee`
- p ∈ `L_wrist, R_wrist, nose, head_back, L_hip, R_hip, waist_L, waist_R, belly, L_ankle, R_ankle, L_knee, R_knee`

## 谓词（predicate）
`{"signal": ..., "args": [...], "op": "approx"|"ge"|"le", "value": 数值, "tol": 数值或null}`

- `approx`：|x − value| ≤ tol
- `ge`：x ≥ value
- `le`：x ≤ value
- **PDF 没给容差时，tol 填 null**，由系统用默认值（角度 15°），并标记为研究者设定

## 时间算子（temporal）
- `F`：在该拍窗口内某一时刻满足（击拍姿态，最常见）
- `G`：窗口内始终满足（"保持"）

## 不可量化时
姿态信号表达不了的条目（如"前推""向后交叉步""轻触""迈步方向"），放进 `visual` 字段，交给视觉大模型判断。

## v1.1 扩展：析取
`{"any_of": [[谓词, ...], [谓词, ...]]}` 可与普通谓词并列出现，表示"满足其中任一组（组内为'且'）"。用于"任一侧吸腿""一臂上举一臂下垂（左右皆可）"等情况。
