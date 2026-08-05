"""Test with_structured_output(method='json_mode') + JSON keyword in prompt."""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage


class QueryClassification(BaseModel):
    query_type: str = Field(description="One of: experimental_result, method, background, general")


llm = ChatOpenAI(
    base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
    model=os.getenv("LLM_MODEL", "deepseek-v4-flash"),
    api_key=os.getenv("LLM_API_KEY"),
    temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
    max_tokens=int(os.getenv("LLM_MAX_TOKENS", "4096")),
    timeout=60,
    max_retries=3,
)


def test_json_mode_with_json_keyword(query: str):
    """method='json_mode' + prompt 里带 JSON 关键词"""
    print(f"\n  测试: json_mode + JSON关键词: ", end="", flush=True)
    try:
        structured_llm = llm.with_structured_output(QueryClassification, method="json_mode")
        result = structured_llm.invoke([
            SystemMessage(content="你是一个查询分类器。请用JSON格式输出分类结果。"),
            HumanMessage(content=query),
        ])
        print(f"✅ → {result.query_type}")
        return True, result.query_type
    except Exception as e:
        print(f"❌ {str(e)[:120]}")
        return False, None


def test_json_prompt(query: str):
    """手动 JSON prompt 对照"""
    print(f"\n  手动 JSON prompt: ", end="", flush=True)
    try:
        resp = llm.invoke([
            SystemMessage(content="只输出 JSON，格式: {\"query_type\": \"experimental_result\"}，可选值: experimental_result, method, background, general。"),
            HumanMessage(content=query),
        ])
        data = json.loads(resp.content)
        print(f"✅ → {data.get('query_type', '?')}")
        return True, data.get("query_type")
    except Exception as e:
        print(f"❌ {str(e)[:120]}")
        return False, None


if __name__ == "__main__":
    print(f"模型: {os.getenv('LLM_MODEL')}")
    print(f"API: {os.getenv('LLM_BASE_URL')}")
    print("="*60)

    queries = [
        "该模型在ImageNet上的准确率是多少？",
        "如何处理变长输入序列？",
        "这篇论文的动机是什么？",
        "今天天气怎么样",
    ]

    for q in queries:
        print(f"\n查询: {q}")
        test_json_mode_with_json_keyword(q)
        test_json_prompt(q)

    print("\n" + "="*60)
    print("完成")
