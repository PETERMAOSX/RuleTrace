# RuleTrace

<p align="center">Shaoxiong Mao<sup>1</sup>, Yang Lyu<sup>1,*</sup>, Lu Yin<sup>2</sup>, Zhunga Liu<sup>1</sup><br>
<sub><sup>1</sup>西北工业大学自动化学院 &nbsp;·&nbsp; <sup>2</sup>上海对外经贸大学体育与健康学院 &nbsp;·&nbsp; <sup>*</sup>通讯作者</sub></p>

<p align="center"><a href="https://petermaosx.github.io/RuleTrace/"><b>🌐 项目主页</b></a> &nbsp;·&nbsp; <a href="README.md">English</a> &nbsp;·&nbsp; 论文：审稿中</p>

**基于书面规则、可追溯的动作质量评估**：面向健美操以及同类"有书面标准、配乐固定、所有学员练同一套编排"的运动
（广播体操、啦啦操、团体操课等）。

RuleTrace 读一遍规则文档，把每条要求编译成可在 3D 姿态上执行的检查；借助音乐定位学员视频里的每一拍；最后生成报告，
**每个判定都指向文档中的一句原文和视频中的一个时刻**。不需要带分数的训练视频；如果有少量老师评过分的视频，
还可以学习老师的打分尺度。

<p align="center"><img src="docs/assets/eightcount.gif" width="860" alt="RuleTrace 报告中的一个八拍"></p>
<p align="center"><sub>RuleTrace 为一名学员生成的网页报告中的一个八拍（人脸已模糊）。左：学员与标准示范逐拍对照，下方色条为每拍的判定；
右：每个有规则的拍子的动图、规则原文、判定和测量值。</sub></p>

## 流程

<p align="center"><img src="docs/assets/overview.png" width="900" alt="RuleTrace 流程"></p>
<p align="center"><sub>多模态大模型把规则文档的每句话编译成信号时序逻辑公式（1）；借助音乐在视频中定位每一拍（2）；
姿态信号给出每条要求的鲁棒度和三值判定（3）；如果有少量老师评分，再学习单调、可追溯的打分（4）。</sub></p>

| 阶段 | 做什么 | 模块 |
|---|---|---|
| 音乐锚定 | 与标准配乐的起音包络做互相关；恒定速度节拍网格 | `ruletrace.audio` |
| 时间定位 | 每拍区间 = 音乐网格 + 学员自己的抢拍/拖拍，用 Viterbi（带状 DTW）对无标注共识模板精确求解 | `ruletrace.grounding` |
| 规则编译 | 视觉大模型把文档（文字 + 示范图）翻译成固定谓词库；人工审核；自动生成镜像侧；用示范视频校准阈值 | `ruletrace.compiler` |
| 规则判定 | 3D 姿态上的 STL 鲁棒度；三值判定（✔ / ✘ / ?），带视角和可见性门控 | `ruletrace.stl` |
| 打分 | 预先规定的加权（规则 50%、节奏 25%、相似度 25%）；可选的学习校准（DRS）和 jackknife+ 区间 | `ruletrace.scoring`、`ruletrace.drs` |
| 解释（可选） | 大模型判断姿态表达不了的要求，并依据测量值写反馈；不参与打分 | `ruletrace.explain` |
| 报告 | 网页报告：每拍动图、文档原文、测量值和判定 | `ruletrace.report` |

<p align="center"><img src="docs/assets/timeline.png" width="900" alt="音乐同步"></p>
<p align="center"><sub>真实录像上的时间定位（人脸已模糊）：与配乐同步后，视频中 28 个八拍、共 224 拍的位置全部确定。</sub></p>

<p align="center"><img src="docs/assets/verdicts.gif" width="640" alt="逐拍判定"></p>
<p align="center"><sub>两名学生（老师评分 100 和 60）在同一组拍子上的逐条判定，依据测得的姿态绘制：绿 = 达标，红 = 未达标，
灰 = 该拍没有规则。</sub></p>

## 安装

```bash
git clone https://github.com/PETERMAOSX/RuleTrace && cd RuleTrace
pip install -e ".[pose,learn]"        # CPU；有 CUDA 用 ".[gpu,learn]"
# 系统依赖：ffmpeg（规则编译另需 poppler-utils）
```

姿态模型（RTMW3D，经 [rtmlib](https://github.com/Tau-J/rtmlib)）首次使用时自动下载。

## 评估一段视频

```bash
ruletrace analyze my_routine.mp4 --pack packs/aerobics_v1 --out runs/me
# 输出 runs/me/report/index.html 和 runs/me/result.json
```

视频需使用与标准视频相同的音乐（相关性低时报告会提示），全身入镜，最好正面拍摄。
`--media skeleton` 让报告中只显示学员骨架，不含视频画面。

## 动作包（choreography pack）

一套编排固定不变的内容都放在动作包里：配乐的起音包络（不含音乐本身）、共识模板、编译好的规则、示范视频的拍区间和关键点，
以及可选的学习校准。格式见 [docs/PACK_FORMAT.md](docs/PACK_FORMAT.md)。为新编排制作动作包：

```bash
ruletrace compile rules.pdf --sections '{"1":[1,7],"2":[8,12]}' --out compiled/
ruletrace expand compiled/compiled_front.json --layout layout.json --corrections corrections.json --out rules.json
ruletrace build-pack --ref ref.mp4 --exemplar demonstration.mp4 --recordings a.mp4 b.mp4 \
                     --rules rules.json --units 28 --out packs/my_routine
```

编译器可接入 Ollama 或任何 OpenAI 兼容接口的视觉大模型（环境变量 `RULETRACE_LLM_BACKEND / URL / MODEL / KEY`）；
论文中使用本地部署的 Qwen3.8（27B）。

## 学习校准（可选）

有少量老师评过分的视频时：`python scripts/dump_atoms.py ...` → `python -m ruletrace.drs.train atoms.pkl drs.json`。
模型通过光滑化的判定器学习老师对规则组、节奏和相似度的权重，分数对每条规则的鲁棒度保持单调；导出文件不含分数和身份。

## 在线演示

`demo/app.py` 是一个 Gradio 应用，可部署到 Hugging Face Spaces、魔搭创空间或 Docker：

```bash
pip install -e ".[demo]" && RULETRACE_PACKS=packs python demo/app.py
python scripts/make_space.py --pack packs/aerobics_v1 --out space/     # 生成可直接推送的 Space 目录
```

上传的视频在报告生成后立即删除。部署细节见 [docs/DEPLOY.md](docs/DEPLOY.md)。

## 复现论文

`experiments/` 保存了论文实际运行的研究代码：健美操主实验（`experiments/aerobics`）和 8 个公开数据集上的测试，
以及我们为这些数据集撰写的规则文档（`experiments/other_sports`）。课堂视频、课程规则文档和老师评分不公开
（见 [docs/PRIVACY.md](docs/PRIVACY.md)）。

## 测试

```bash
pip install -e ".[dev,learn]" && pytest
```

端到端测试用合成数据（点击音轨、火柴人、伪姿态模型）搭建动作包，检查系统能否找出学员的拖拍和做错的拍。

## 隐私

本仓库不含任何学员数据；动作包不含音频、学员姿态和分数；在线演示不保留任何内容。发布动作包或演示前请对照
[docs/PRIVACY.md](docs/PRIVACY.md) 的检查清单。

## 引用

```bibtex
@article{ruletrace2026,
  title  = {RuleTrace: Traceable Action Quality Assessment Grounded in Written Rules},
  author = {Mao, Shaoxiong and Lyu, Yang and Yin, Lu and Liu, Zhunga},
  year   = {2026},
  note   = {under review}
}
```

## 许可

代码采用 Apache-2.0。第三方模型遵循各自许可（RTMW3D / rtmlib：Apache-2.0；所用视觉大模型的许可请自行确认）。
`experiments/` 中用到的公开数据集遵循其原始条款。
