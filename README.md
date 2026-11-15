# RAG 知识库问答系统（Redis 持久化版）

## 1. 项目介绍

本项目基于 Python、LangChain、FastAPI 和 Redis 实现 RAG（Retrieval-Augmented Generation，检索增强生成）知识库问答系统。

系统通过加载外部知识库，将文本切分为多个文本块，使用 Embedding 模型将文本转换为向量，并将向量数据持久化存储在 Redis 中。

用户提问时，系统将问题向量化，在 Redis 向量数据库中检索相关知识片段，再将检索结果与用户问题一起传递给大语言模型，生成最终答案。

本项目在基础 RAG 实现的基础上，引入 Redis 向量存储，实现知识库向量数据的持久化。

## 2. 核心功能

- **知识库加载：** 加载外部知识文件，并进行文本切分。
- **文本向量化：** 使用 Embedding 模型将文本转换为向量。
- **向量持久化：** 使用 LangChain RedisVectorStore 将向量数据存储到 Redis。
- **相似度检索：** 根据用户问题，从 Redis 中检索相关文档片段。
- **答案生成：** 将检索结果传递给大语言模型，生成回答。
- **API 接口：** 使用 FastAPI 提供知识库问答服务。

## 3. 项目架构

外部知识库
    |
    v
知识库加载与文本切分
    |
    v
Document 文档对象
    |
    v
Embedding 向量化
    |
    v
RedisVectorStore
    |
    v
Redis 持久化存储
    |
    v
用户提交问题
    |
    v
问题向量化
    |
    v
Redis 相似度检索
    |
    v
检索结果 + 用户问题
    |
    v
大语言模型生成答案
    |
    v
返回最终回答


## 4. 核心技术栈

     技术                     作用     
     ---                     ---    
     Python                 项目开发语言     
     LangChain              构建 RAG 应用流程     
     FastAPI                提供 HTTP 问答接口     
     Pydantic               请求数据校验     
     Redis Stack            向量数据持久化存储与检索     
     RedisVectorStore       LangChain Redis 向量存储接口     
     text-embedding-v3      文本向量化模型     
     qwen-plus              大语言模型，负责答案生成     

## 5. 核心实现说明

### 5.1 知识库加载与切分

加载外部知识库文件，将原始文本切分为多个文本块，并封装为 LangChain 的 Document 对象。

### 5.2 向量数据库构建

使用 Embedding 模型将 Document 文本转换为向量，通过：
RedisVectorStore.from_documents()
完成文本向量化，并将向量及相关文档信息写入 Redis，构建向量索引。

项目使用的 Redis 索引名称为：
rag_v3_knowledge

### 5.3 连接已有向量索引

首次构建向量数据库后，后续应用运行时不需要每次重新加载全部知识库并重新构建索引。

通过：

`RedisVectorStore.from_existing_index()`

连接已经存在的 Redis 向量索引，直接进行后续检索。

### 5.4 相似度检索

用户提出问题后，使用 Embedding 模型将问题转换为向量，再从 Redis 向量数据库中检索相关 Document 文档片段。

### 5.5 大模型生成答案

将用户问题和检索到的知识片段组合，传递给 `qwen-plus` 模型，由模型根据检索内容生成最终回答。

### 5.6 FastAPI 接口

使用 FastAPI 将 RAG 问答功能封装为 HTTP API，通过 `/ask` 接口接收用户问题并返回答案。

## 6. Redis 向量存储的优势
相比仅使用内存向量存储，Redis 持久化向量存储具有以下优势：
数据持久化： 向量数据存储在 Redis 中，应用重启后仍然可以使用已有索引。
避免重复构建： 可以连接已有索引，不必每次启动应用都重新处理全部知识库。
检索效率： 利用 Redis 向量索引能力进行相似度检索。
便于扩展： 为后续多用户、多知识库等应用场景提供存储基础。

7. 项目总结

本项目实现了基于 Redis 持久化向量存储的 RAG 知识库问答流程，掌握了知识库加载、文本切分、Embedding 向量化、
Redis 向量索引构建、已有索引连接、相似度检索以及大模型答案生成等核心技术。