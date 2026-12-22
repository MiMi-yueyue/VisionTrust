# -*- coding: utf-8 -*-
TITLE_CN = '面向计算机视觉的可信推理技术综述：从符号推理到检索增强与幻觉抑制'
TITLE_EN = 'A Survey of Trustworthy Reasoning in Computer Vision: From Symbolic Reasoning to Retrieval-Augmented Generation and Hallucination Mitigation'
AUTHOR = '冯煜明'
AUTHOR_EN = 'FENG Yuming'
AFFILIATION = '华南农业大学 数学与信息学院（软件学院），广州 510642'
AFFILIATION_EN = 'College of Mathematics and Informatics (College of Software), South China Agricultural University, Guangzhou 510642, China'
EMAIL = '3394932281@qq.com'
TITLE_COVER_LINES = ['面向计算机视觉的可信推理技术综述：', '从符号推理到检索增强与幻觉抑制']
TITLE_SHORT = '可信视觉推理综述'
GITHUB = 'https://github.com/MiMi-yueyue/VisionTrust'
JOURNAL = '计算机工程与应用（北大核心）'
DATE_CN = '2026年12月22日'
STUDENT_ID = '202425220702'
ADVISOR = '王美华  副教授'
MAJOR = '软件工程'
COLLEGE = '数学与信息学院（软件学院）'
VIDEO_NAME = 'VisionTrust_demo_60s.mp4'
PAPER_FILE_STEM = '202425220702_冯煜明_面向计算机视觉的可信推理技术综述'

ABSTRACT_CN = '''人工智能推理正从封闭的符号系统走向以大模型为中心、能够调用外部知识的开放系统，但生成流畅并不等于结论可靠。本文以“符号推理—神经推理—大模型推理—检索增强与幻觉抑制”为技术演进主线，梳理规则系统、知识图谱、图网络、神经符号学习、思维链与大模型智能体、检索增强生成等代表性工作。针对现有综述多聚焦单一范式的不足，提出“表示层—推理机制—知识来源—验证方式”四维统一分类框架，并在数据效率、算力成本、可解释性、组合泛化与失效模式等方面比较四类范式的边界。进一步将分析聚焦于计算机视觉，归纳物体、属性、关系与计数等视觉幻觉形态，讨论视觉对比解码、后置定位—纠正、检索增强与选择性预测等抑制路径。为检验综述中的证据闭环思想，实现了一个可运行的前后端原型系统 VisionTrust：后端以 Java 21 实现 ResNet12 小样本分类、均值—方差校准、原型自适应更新、本地 BM25 证据检索及确定性声明核验，前端为原生 Web 工作台。在 BloodMNIST 的 3-way 5-shot 界面演示中，系统正确给出嗜碱性粒细胞的 top-1 判断（置信度 97.4%），并能对类别冲突与“可直接确诊白血病”等越界声明进行拦截。需要强调，该系统仅用于课程研究演示，不等同于临床诊断。最后给出面向可靠视觉推理的评测、证据溯源、不确定性与人机协同等研究方向。'''

ABSTRACT_EN = '''Reasoning in artificial intelligence is moving from closed symbolic systems toward open systems centered on large models and external knowledge, yet fluent generation is not equivalent to reliable conclusions. Following the mainline of symbolic reasoning, neural reasoning, large-model reasoning, and retrieval augmentation with hallucination mitigation, this survey reviews rule-based systems, knowledge graphs, graph networks, neuro-symbolic learning, chain-of-thought and agentic prompting, and retrieval-augmented generation. We propose a four-coordinate taxonomy—representation, inference mechanism, knowledge source, and verification—and compare the paradigms in terms of data efficiency, computation, interpretability, compositional generalization, and failure modes. Focusing on computer vision, we organize object, attribute, relation, and counting hallucinations and discuss visual contrastive decoding, post-hoc correction, retrieval augmentation, and selective prediction. To examine the evidence-loop idea in practice, we implement VisionTrust, a runnable front-end/back-end prototype. Its Java 21 back end combines a ResNet12 few-shot classifier with mean-variance calibration, prototype adaptation, local BM25 evidence retrieval, and deterministic claim verification; the front end is a native Web workbench. On a BloodMNIST 3-way 5-shot demonstration, the system predicts basophil with 97.4% confidence and blocks both class-conflicting and out-of-scope diagnostic claims. The prototype is a course research demonstration, not a clinical diagnostic system. We conclude with directions on evaluation, evidence tracing, uncertainty, and human-AI collaboration for trustworthy visual reasoning.'''

KEYWORDS_CN = '计算机视觉；可信推理；神经符号；大语言模型；检索增强生成；幻觉抑制'
KEYWORDS_EN = 'computer vision; trustworthy reasoning; neuro-symbolic; large language models; retrieval-augmented generation; hallucination mitigation'
CLC = 'TP391.41'
DOC_CODE = 'A'
