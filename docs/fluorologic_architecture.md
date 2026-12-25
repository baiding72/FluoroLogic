# FluoroLogic: BODIPY 分子电位智能推理引擎
**项目架构与核心模块深度解析**

---

## 1. 项目愿景与整体架构

**FluoroLogic** 旨在构建一个由多模态大型语言模型（LLM/VLM）驱动的**“化学家智能体 (BodiMechanist Agent)”**。本项目基于 LangGraph 框架构建多智能体工作流，结合了强大的计算化学专有工具（RDKit、构象力场、Hammett 电子效应等）与数据库检索技术（RAG / CBR）。

该智能体不仅能对已有的 BODIPY（氟硼二吡咯）分子进行电化学性质（还原电位）的高效检索与对比归纳，更具备对**全新未知分子**执行从二维拓扑推演三维构象、量化空间与电子效应，并最终外推预测还原电位区间的完整分析管线。

### 核心架构图解

```mermaid
graph TD
    User([终端用户]) -- 上传分子图片/文本 --> GUI[Gradio UI 前端]
    
    subgraph 前端与网关代理
        GUI -- 文本/提示词组合 --> VLM{动态OCR与路由}
        VLM -- "图片解析 SMILES" --> Agent[核心 Agent (LangGraph)]
        VLM -- "纯文本请求" --> Agent
    end
    
    subgraph 逻辑控制层 (src/agent)
        Agent -- 绑定 --> Prompts(Prompts: 决策与检索规则)
        Agent -- 调用底座 --> LLMs(Model Factory)
        LLMs ..-> Qwen[Qwen Max]
        LLMs ..-> GPT4[GPT-4o]
        LLMs ..-> DeepSeek[DeepSeek]
    end
    
    subgraph 智能体工具箱 (src/tools)
        Agent -- "工具调用 (Tool Call)" --> Tools{Toolkit}
        Tools --> T1[分子数据检索]
        Tools --> T2[电子效应计算器]
        Tools --> T3[空间构象分析器]
        Tools --> T4[新分子预测引擎]
        Tools --> T5[可视化绘图工具]
    end
    
    subgraph 数据支撑层 (data)
        T1 <--> DB1[(molecules.json<br>DFT实测案例库)]
        T2 <--> DB2[(Hammett.csv<br>电子元器件库)]
    end
```

---

## 2. 核心模块详解

整个系统依照高内聚、低耦合原则划分为多个功能各异的模块，集中在 `src/` 目录下。

### 2.1 代理控制中心 (`src/agent/`)

负责智能体的初始化、大模型生命周期管理和任务规划决策。

*   **`core.py` (Agent Builder & Graph)**
    系统的运行大脑。基于 `LangGraph` 定义了一套 StateGraph 工作流：包括 `reasoner_node` (推理节点) 和 `ToolNode` (工具执行节点)。支持智能体对多工具的动态递归调用，最高深度可达 50 层。
*   **`model_factory.py` (Model Factory)**
    大模型底座接管工厂。支持在多个主流 LLM 间动态平滑切换（深蓝, Qwen 开发版/专业版, GPT-4, Gemini）。尤为出色的是其针对多模态（视觉）的动态适配机制：例如对 Qwen 模型组会自动桥接至 `qwen-vl-plus` / `qwen-vl-max` 以支持强视觉解析。
*   **`prompts.py` (System Prompts)**
    Agent 的“行事准则”。内部存储并维护针对 BodiMechanist 的详尽系统提示词。定义了 Agent 遇到不同查询情况（简单查库、机理对比判断、新分子未知求导、处理图片）时的标准化思考路径，以最大程度消除大模型固有的工具滥用和事实幻觉。

### 2.2 化学分析工具箱 (`src/tools/`)

这是智能体手拿的“手术刀”，主要提供了五类极具深度的专用化学技能：

#### ① 知识检索与对比学习器 (`retrieval.py`)
该模块直接读取核心成果库 `data/processed/molecules.json`，是智能体优先寻找答案的真理之源。
*   **`query_bodi_database`**: 支持精准依据“分子 ID”或经视觉模型提取的“规范化 SMILES (Canonical SMILES)”在库中捞取包含 DFT 电位、几何重组数据的详细台账。
*   **`query_by_mechanism`**: 基于机理特征（如电子推拉、高共轭、空间扭转度）泛化检索案例群。
*   **`find_activity_cliff`**: 检测“Activity Cliff Pair（活性悬崖对）”。能通过 RDKit Morgan 指纹对比结构高斯相似性，反向计算出两个分子尽管结构相似，但电位差极大的真实原因进行因果揭示。

#### ② 电子效应评价器 (`electronic.py`)
主要承载 `HammettCalculator`。
*   从 `data/Hammett.csv` 中读取海量取代基（-NO₂, -CF₃, 苯基衍生物等）的电子常数。
*   利用 RDKit 子结构匹配（按 SMARTS 从大到小降序精确抓取特定基团），量化复杂分子各个位点的 Sigma 诱导/共振引力常数。

#### ③ 几何构象与空间效应探测器 (`steric_tool.py` / `structure.py`)
结合三维力场，进行几何测量。
*   计算分子 Meso 位二面角偏转差异、面外空间位阻高度以及核骨架平行度（RMSD）。这在判断重排机制（Flattening/Twisting/Rigid）时起到决定性作用。

#### ④ 未知新分子预测总线 (`new_molecule_analyzer.py`)
针对未被包含进数据库内的全新设计，自动触发全套 LFER（线性自由能关系）推演五步管道：
1.  **组分扫描**：对新 SMILES 的取代基分块剥离及子结构分类。
2.  **降级 3D 构象构建**：使用 RDkit 的 ETKDG 给初始坐标并送入 MMFF94 力场迭代，生成超低成本近似 3D 分子。
3.  **空间拓扑解析**：根据力场生成的劣质 3D 模型量化核心面曲率与侧链干涉风险。
4.  **电子效应联立**：调用电子模块计算网络总诱导张力 (Σσ)。
5.  **线性外推（置信度降级）**：结合 Morgan 相似度在案例库中找到最近邻居（Top Peers），叠加前四步提取的参量偏差预测目标电位还原区间及最终置信度评估。

#### ⑤ 视觉渲染工具 (`molecule_image.py`)
*   **`draw_molecule`**: 依托 RDKit Cairo 生成高分辨率分子结构 PNG，并以 Base64 流硬编码入 Markdown 传回通信流前端。
*   **`compare_molecule_structures`**: 支持双组分“Before/After”的对照图形生成，直观展示活性悬崖结构断层。

### 2.3 交互门户 (`app.py`)
前端应用大门。基于 `Gradio` 构建的一个极具现代化质感（仿 ChatGPT Layout）的全栈聊天系统。
*   **事件总线 (Event Loop)**：实现了聊天对话气泡、消息流式解码和后端 Agent 队列的通信。
*   **多模态增强拦截**：专门针对部分模型（如标准的文本生成 API）原生拒绝接收图像载荷问题，通过隔离方案“在对话入向入口单独启动轻量级 VLM 进行单点 SMILES OCR”解耦文字推理与图像感知。
*   **代码透传**：截获 Agent 返回的底层 Markdown UI 画布标签，进行前端无损渲染。

---

## 3. 工作流实战案例 (Workflow Showcase)

当用户在界面丢入一张从未见过的、在 Meso 位接了极其笨重基团的 BODIPY 设计分子图片时：

1.  **VLM 预处理**：`app.py` 的前端探测器拦截图像，秘密单点通讯 `qwen-vl-max` 输出确切的 SMILES。
2.  **认知搜索**：Agent 苏醒，接管 SMILES。它的 System Prompts 强行指令它调用 `query_bodi_database`。但由于它是从未见过的设计，工具反馈 `NotFound`。
3.  **预测接管**：Agent 没有放弃，转头调用 `analyze_new_molecule`，交出那串新分子的 SMILES。
4.  **物理仿真**：工具库在内网闭环境拉出结构树，执行力场渲染，得出巨大二面角引起的离域破坏。查 `Hammett` 叠加所有负号电子效应后推算出 -1.33V。
5.  **图文并茂回传**：Agent 组合物理参数作为结论，顺手调用 `draw_molecule` 生成一幅二维化学图像图，一并打包流式输送，呈现在用户的聊天对话框中！
