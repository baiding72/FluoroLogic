# FluoroLogic 项目架构图

该项目是一个基于 LangGraph 和 Gradio 构建的智能体（Agent）应用，用于 BODIPY 分子电位预测和结构分析。

以下是该项目的系统架构图：

```mermaid
graph TD
    %% 用户交互层
    User([用户]) <--> UI[Gradio Chat UI <br/> app.py]
    
    %% 核心智能体层
    subgraph 核心智能体模块 src/agent
        UI <--> AgentCore[AgentBuilder <br/>核心图构建器 core.py]
        AgentCore <--> StateGraph[LangGraph StateGraph <br/>状态图工作流]
        
        StateGraph <--> LLM[LLM Node / Reasoner]
        StateGraph <--> ToolNode[Tool Node]
        
        LLM <--> ModelFactory[ModelFactory <br/>模型工厂 model_factory.py]
    end
    
    %% 模型提供商
    subgraph 大语言模型
        ModelFactory -.-> Qwen[Qwen <br/>Plus/Max]
        ModelFactory -.-> DeepSeek[DeepSeek]
        ModelFactory -.-> Gemini[Gemini 3 Pro]
        ModelFactory -.-> GPT4[GPT-4o]
    end
    
    %% 工具层
    subgraph 插件库 src/tools
        ToolNode --> RetTools[Retrieval Tools <br/>数据库检索相关]
        ToolNode --> ElecTools[Electronic Tools <br/>电子效应/Hammett相关]
        ToolNode --> StrucTools[Structure Tools <br/>重组能/结构分析相关]
        ToolNode --> ImageTools[Image Tools <br/>分子图像识别/绘制]
        ToolNode --> OtherTools[Anomaly / Steric / Optics 等]
    end
    
    %% 数据层
    subgraph 数据层 data/
        RetTools --> Data[(BODI Database / csv/json)]
    end
```

### 架构说明

1. **表现层 (UI)**: 
   - `app.py`: 基于 Gradio 实现的聊天类型界面。处理多模态输入（文本与图片上传），并将请求提交至 Agent，并实现界面级别的流式输出响应。
   
2. **控制与路由层 (Agent Core)**: 
   - `src/agent/core.py`: 使用 LangGraph 构建 `StateGraph`，定义了 "reasoner" 节点与 "tools" 节点的循环调用图（ReAct 范式）。
   - `AgentBuilder` 支持在运行时动态切换大语言模型。
   
3. **模型支持 (Models)**:
   - `src/agent/model_factory.py`: `ModelFactory` 统一管理 LangChain `ChatModel` 实例的创建，解耦了对各个模型提供商（OpenAI SDK/Google GenAI 等）的依赖。

4. **工具扩展 (Tools)**:
   - 各种专属工具均放置于 `src/tools/` 目录，被统一注册为节点供 Agent 使用，包括知识库检索、电子效应计算、图像转换 (SMILES) 等功能。

5. **数据存储**:
   - `data/` 目录存放本地所用的 BODI 等相关分子知识库、向量等数据集（Retrieval工具的数据来源）。
