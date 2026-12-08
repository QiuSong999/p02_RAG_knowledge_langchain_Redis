
"""
该模块负责：使用 TextLoader 读取知识库文件，
并使用 LangChain 将文本切分成多个 Document。
"""

"""
知识库加载模块。
    主要职责：
        1. 读取 knowledge/knowledge.txt 文件。
        2. 根据知识库自身的标题结构进行第一次切分。
        3. 使用 LangChain 的文本切分器进行第二次长度切分。
        4. 返回 Document 列表，供后续 Embedding 和向量检索使用。
"""

from pathlib import Path    # Path 是 Python 标准库 pathlib 中的类，用来处理文件路径
import re                   # 导入正则表达式模块，用来识别知识库中的标题

from langchain_community.document_loaders import TextLoader     # 导入文本加载器
from langchain_core.documents import Document                   # 导入 Document 文档对象
from langchain_text_splitters import RecursiveCharacterTextSplitter
    # 导入 LangChain 的文本切分器（递归按字符分割文本）


### 1、定义文本加载和切割函数
# 函数最终返回切分后的 Document 列表
# 流程：读取知识库文件 → 按文档结构切分 → 按长度二次切分 → 返回 Document 列表
def load_knowledge():
    """读取知识库，并返回切分后的 Document 列表"""

    ## 1.1 获取加载知识库的地址（非固定写死）
    rag_dir = Path(__file__).resolve().parent
    # 获取当前 loader.py 所在的上一级 rag 目录
    # ★rag_dir 保存的是一个 Path 对象，表示 rag 文件夹的路径。
    """
    __file__：      表示当前文件（loader.py）的路径。
    Path(__file__)：把文件路径转换成 Path 对象，以便操作路径。
    .resolve()：    将路径解析为绝对路径。
    .parent：       获取当前路径的上一级目录。
    """
    project_dir = rag_dir.parent    # 获取 rag 文件夹的上一级目录，也就是项目根目录。

    # 拼接出知识库文件 knowledge.txt 的完整路径
    knowledge_path = project_dir / "knowledge" / "knowledge.txt"


    ## 1.2 使用 TextLoader 读取知识库内容
    loader = TextLoader(
        str(knowledge_path),       # 把知识库文件的路径对象转换成字符串
        encoding="utf-8"           # 指定文件编码，正确读取中文
    )       # 只是创建加载器对象，还没有真正读取文件内容

    """
    文本文件加载器（属于文档加载器 Document Loader）。

    它的核心作用：
    把电脑本地的一个普通文本文件（如 .txt 文件），
    读取并转换成 LangChain 认识的 Document 对象。

    TextLoader(
        file_path="str/Path",       # 必填：要加载的文本文件路径
        encoding="str",             # 选填：文件编码格式，例如 utf-8、gbk
        autodetect_encoding=False   # 选填：是否自动检测文件编码
    )
    """

    documents = loader.load()  # ★.load()：读取文件并返回由 Document 对象组成的列表。

    """
    此时：
        documents = [
            Document(
                page_content="知识库文件中的完整文本内容……",
                metadata={"source": "知识库文件路径"}
            )
        ]

    其中：
        documents[0]                第一个 Document 对象
        documents[0].page_content   文件读取到的完整文本内容
        documents[0].metadata       文件的附加信息，通常包含 source 文件路径
    """


    ## 1.3 第一级切分：根据知识库自身的标题结构进行切分

    # 从 TextLoader 返回的 Document 对象中提取完整文本
    full_text = documents[0].page_content

    # 保存知识库原始文件的 metadata，例如 source 文件路径
    original_metadata = documents[0].metadata

    # 获取公司名称，作为每个文本块的上下文信息
    company_name = "央视国际网络无锡有限公司"

    # 保存第一次结构化切分得到的文本块
    structured_documents = []

    # 当前一级栏目，例如：企业简介、业务板块、所获荣誉
    current_section = ""

    # 当前二级栏目，例如：视频业务、制作业务、2020年度
    current_topic = ""

    # 保存当前正在收集的文本内容
    current_content = []


    # 定义函数：将当前收集的内容整理成一个 Document 对象
    def save_current_chunk():

        # 如果当前没有正文内容，就不创建 Document
        if not current_content:
            return

        # 将当前收集的多行文本合并成完整正文
        content = "\n".join(current_content).strip()

        # 正文为空时，不创建 Document
        if not content:
            return

        # 根据当前栏目和主题，生成文本块标题
        if current_topic:
            topic_name = current_topic
        else:
            topic_name = current_section

        # 给文本块添加公司名称和主题上下文
        page_content = (
            f"公司名称：{company_name}\n"
            f"所属栏目：{current_section}\n"
            f"所属主题：{topic_name}\n"
            f"正文内容：\n{content}"
        )

        # 创建 Document 对象，并保留原始 metadata
        structured_documents.append(
            Document(
                page_content=page_content,
                metadata={
                    **original_metadata,
                    "section": current_section,
                    "topic": topic_name
                }
            )
        )

        # 清空当前内容，准备收集下一个文本块
        current_content.clear()


    # 按行遍历知识库全文
    for line in full_text.splitlines():

        # 去除每行首尾的空白字符
        line = line.strip()

        # 跳过空行
        if not line:
            continue

        # 跳过知识库开头单独出现的公司名称，避免生成无实际内容的文本块
        if line == company_name:
            continue

        # 识别一级栏目标题，例如：【企业简介】、【组织架构】
        if re.match(r"^【.*】$", line):

            # 先保存上一个栏目收集的内容
            save_current_chunk()

            # 更新当前一级栏目
            current_section = line.strip("【】")

            # 切换一级栏目时，清空二级主题
            current_topic = ""

            continue

        # 识别业务板块标题，例如：一、视频业务、二、制作业务
        business_match = re.match(r"^[一二三四五六七八九十]+、.+$", line)

        # 识别荣誉年度标题，例如：2020年度、2019年度
        year_match = re.match(r"^\d{4}年度$", line)

        if business_match or year_match:

            # 先保存上一个主题收集的内容
            save_current_chunk()

            # 更新当前二级主题
            current_topic = line

            continue

        # 普通正文内容，添加到当前文本块
        current_content.append(line)

    # 循环结束后，保存最后一个文本块
    save_current_chunk()

    ## 1.4 第二级切分：使用 LangChain 文本切分器进行长度控制
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,       # 每个文本块的目标长度
        chunk_overlap=80,     # 相邻文本块保留 80 个字符的重叠
        length_function=len,  # 使用 Python 的 len() 计算文本长度
        separators=[
            "\n\n",
            "\n",
            "。",
            "！",
            "？",
            "；",
            "，",
            " ",
            ""
        ]
        # ⭐设置切分时优先考虑的分隔符：
        # 先尝试段落换行，再尝试换行、中文标点等；
        # "" 表示必要时可以逐字符切分。
    )

    # ★split_documents() 才是真正执行第二级切分的步骤。
    # 第一级已经按栏目和主题切分；
    # 第二级只负责处理仍然过长的文本块。
    chunks = text_splitter.split_documents(structured_documents)

    # 返回最终切分后的 Document 列表，交给后续的向量入库流程
    return chunks
"""
第一级切分解决的是主题边界问题，第二级解决的是文本长度问题。
--------------------------------------------------
第一级：结构化切分
                原始 knowledge.txt
                  完整企业知识库
                       ↓
            Python 正则表达式 + 遍历文本行
            识别一级栏目、业务主题、年度标题
                      ↓
             11 个结构化 Document
        每个 Document 保留 section、topic 元数据

·················

第二级：长度切分
        RecursiveCharacterTextSplitter
        chunk_size=500，chunk_overlap=80
                      ↓
             最终 Document 列表
        供后续 Embedding 和向量存储使用
"""


### 2、测试文本切分结果
if __name__ == "__main__":

    chunks = load_knowledge()

    print(f"\n知识库最终切分为 {len(chunks)} 个文本块\n")

    for index, document in enumerate(chunks, start=1):

        print("=" * 80)
        print(f"文本块编号：{index}")
        print(f"所属栏目：{document.metadata.get('section')}")
        print(f"所属主题：{document.metadata.get('topic')}")
        print(f"文本长度：{len(document.page_content)}")
        print("文本内容：")
        print(document.page_content)
        print()

    """
    此时：
        chunks = [
                   Document(
                       page_content="Python 是一种高级编程语言……",
                       metadata={"source": "D:\\AI项目\\p02_RAG_knowledge_langchain_Redis\\knowledge\\knowledge.txt"}
                       ),
                   Document(
                       page_content="FastAPI 是一个基于 Python 的 Web 框架……",
                       metadata={"source": "知识库文件路径"}
                       ),
                    ……
                ]
        ~~~~~
        注意：
            1. chunks 的类型是 list[Document]。
            2. page_content 保存每个文本块的正文。
            3. metadata 保存文档的附加信息，例如文件来源。
            4. 实际 metadata 的内容以 TextLoader 和文本切分器返回的结果为准。
    """


