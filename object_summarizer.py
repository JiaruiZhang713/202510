"""
意象归纳模块 - 专门用于从图片识别结果中归纳意象列表
仅负责归纳，不做检测
"""
import os
from openai import OpenAI
from typing import List, Optional
from difflib import SequenceMatcher


def summarize_objects_with_llm(
    responses: List[str],
    max_objects: int = 20,
    model_name: str = "qwen3vl"
) -> List[str]:
    """
    使用LLM从多个识别响应中归纳共性意象
    
    这个函数专注于归纳，不做检测
    
    参数:
        responses: 多个图片识别结果的文本列表
        max_objects: 最多归纳出多少个意象
        model_name: 用于归纳的模型
    
    返回:
        List[str]: 归纳出的意象列表（已去除同义词）
    
    示例:
        responses = [
            "图片中有温室大棚,LED植物生长灯,种植架...",
            "现代化农业设施,白色LED灯带,多层种植架...",
            "室内农场,照明设备,水培植物..."
        ]
        objects = summarize_objects_with_llm(responses)
        # 返回: ['大棚', 'LED灯', '种植架', '植物', '农业设施']
    """
    if not responses:
        return []
    
    # 构建归纳prompt
    combined_text = "\n".join([f"图片{i+1}: {resp[:300]}" 
                                for i, resp in enumerate(responses[:20])])  # 限制样本数
    
    归纳_prompt = f"""请分析以下图片的识别结果，归纳出这些图片中出现的核心事物类别。

识别结果:
{combined_text}

要求：
1. 提取所有图片中出现的**核心事物类别**
2. 使用**概括性、通用性**的词汇（如：大棚 而不是 温室大棚、玻璃大棚）
3. **同义词只保留一个**（如：LED灯、照明灯、植物灯 统一为 LED灯）
4. **上下位词选择上位词，选择较为笼统的词汇，但注意不能考虑非常大的词汇，如果已有词中没有上位词，可以总结同一类下的词汇**（如：蔬菜、番茄、白菜 统一为 蔬菜, 但不能总结植物）
5. 按重要性和出现频率排序
6. 用逗号分隔，不要编号，不要解释
7. 限制在{max_objects}个以内

直接输出类别列表："""
    
    try:
        client = OpenAI(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        
        response = client.chat.completions.create(
            model="qwen3-vl-plus-2025-09-23",
            messages=[{"role": "user", "content": 归纳_prompt}],
            stream=False
        )
        
        object_text = response.choices[0].message.content.strip()
        
        # 解析意象列表
        objects = []
        for item in object_text.replace('、', ',').split(','):
            item = item.strip().lstrip('0123456789.、 ')
            if item and len(item) < 15:
                objects.append(item)
        
        return objects[:max_objects]
    
    except Exception as e:
        print(f"LLM归纳失败: {e}")
        return []


def extract_objects_from_response(response: str) -> List[str]:
    """
    从单个模型响应中提取意象列表
    
    参数:
        response: 模型的响应文本（应该是逗号分隔的事物列表）
    
    返回:
        List[str]: 提取出的意象列表
    """
    if not response or not response.strip():
        return []
    
    # 移除多余空白和换行
    response = response.strip().replace('\n', ' ')
    
    # 按逗号或顿号分隔
    objects = []
    for item in response.replace('、', ',').split(','):
        item = item.strip()
        # 移除序号（如 1. 2. 等）
        item = item.lstrip('0123456789.、 ')
        if item and len(item) < 20:  # 过滤过长的短语
            objects.append(item)
    
    return objects


def fuzzy_match_object(detected_object: str, standard_objects: List[str], threshold: float = 0.6) -> Optional[str]:
    """
    将检测到的意象模糊匹配到标准意象列表
    
    参数:
        detected_object: 模型检测到的意象（如："温室大棚"）
        standard_objects: 标准意象列表（如：["大棚", "LED灯", ...]）
        threshold: 相似度阈值 (0-1)
    
    返回:
        Optional[str]: 匹配到的标准意象，如果没有匹配则返回None
    
    示例:
        fuzzy_match_object("温室大棚", ["大棚", "LED灯"]) -> "大棚"
        fuzzy_match_object("植物生长灯", ["大棚", "LED灯"]) -> "LED灯"
    """
    best_match = None
    best_score = threshold
    
    for standard in standard_objects:
        # 方法1: 子串匹配（优先）
        if standard in detected_object or detected_object in standard:
            return standard
        
        # 方法2: 序列相似度
        similarity = SequenceMatcher(None, detected_object, standard).ratio()
        if similarity > best_score:
            best_score = similarity
            best_match = standard
    
    return best_match


def map_detected_to_standard(
    detected_objects: List[str],
    standard_objects: List[str],
    threshold: float = 0.6
) -> List[str]:
    """
    将检测到的意象列表映射到标准意象列表
    
    参数:
        detected_objects: 模型检测到的意象列表
        standard_objects: 标准意象列表（归纳后的）
        threshold: 匹配阈值
    
    返回:
        List[str]: 映射后的标准意象列表
    
    示例:
        detected = ["温室大棚", "LED植物灯", "种植架"]
        standard = ["大棚", "LED灯", "种植架", "植物"]
        result = map_detected_to_standard(detected, standard)
        # 返回: ["大棚", "LED灯", "种植架"]
    """
    mapped = []
    
    for detected in detected_objects:
        matched = fuzzy_match_object(detected, standard_objects, threshold)
        if matched and matched not in mapped:
            mapped.append(matched)
    
    return mapped


def batch_summarize_objects(
    image_paths: List[str],
    model_names: List[str],
    max_objects: int = 20,
    verbose: bool = True
) -> List[str]:
    """
    批量归纳多张图片的意象列表（仅归纳，不检测）
    
    这是一个纯归纳函数，只返回意象列表，不返回表格
    
    参数:
        image_paths: 图片路径列表
        model_names: 要使用的模型列表
        max_objects: 最多归纳多少个意象
        verbose: 是否显示详细信息
    
    返回:
        List[str]: 归纳出的意象列表
    
    工作流程:
        1. 让所有模型识别所有图片，列出事物
        2. 收集所有识别结果
        3. 使用LLM归纳出核心意象（去除同义词）
        4. 返回意象列表
    """
    from vision_model_pipeline import call_vision_model
    
    if verbose:
        print("=" * 70)
        print("📋 意象归纳模式（仅归纳意象列表，不做检测）")
        print("=" * 70)
        print(f"图片数量: {len(image_paths)}")
        print(f"使用模型: {', '.join(model_names)}")
        print(f"最多归纳: {max_objects} 个意象")
        print("=" * 70)
    
    # 收集所有识别结果
    all_responses = []
    
    prompt = """请列出这张图片中所有能看到的事物和场景。
要求：用简洁的名词，用逗号分隔，不要编号。
示例：大棚,植物,LED灯,种植架

直接输出："""
    
    total = len(image_paths) * len(model_names)
    current = 0
    
    for idx, img_path in enumerate(image_paths):
        if verbose:
            print(f"\n[{idx+1}/{len(image_paths)}] 识别图片...")
        
        for model_name in model_names:
            current += 1
            
            try:
                response = call_vision_model(
                    model_name=model_name,
                    image_path=img_path,
                    prompt=prompt,
                    stream=False,
                    enable_thinking=False
                )
                
                all_responses.append(response)
                
                if verbose:
                    print(f"  [{current}/{total}] {model_name}: {response[:50]}...")
            
            except Exception as e:
                if verbose:
                    print(f"  [{current}/{total}] {model_name}: 失败 - {e}")
    
    # 使用LLM归纳
    if verbose:
        print(f"\n{'='*70}")
        print("🤖 使用LLM归纳意象...")
        print(f"{'='*70}")
    
    objects = summarize_objects_with_llm(all_responses, max_objects)
    
    if verbose:
        print(f"\n✅ 归纳完成！共 {len(objects)} 个意象:")
        print(f"  {', '.join(objects)}")
        print("=" * 70)
    
    return objects


if __name__ == "__main__":
    # 测试示例
    print("意象归纳模块测试\n")
    
    # 测试1: 模糊匹配
    print("=" * 50)
    print("测试1: 模糊匹配")
    print("=" * 50)
    
    standard_objects = ["大棚", "LED灯", "种植架", "植物"]
    
    test_cases = [
        "温室大棚",
        "LED植物生长灯",
        "多层种植架",
        "绿色蔬菜",
        "照明设备"
    ]
    
    for detected in test_cases:
        matched = fuzzy_match_object(detected, standard_objects)
        print(f"{detected} -> {matched}")
    
    # 测试2: 批量映射
    print("\n" + "=" * 50)
    print("测试2: 批量映射")
    print("=" * 50)
    
    detected_list = ["温室大棚", "LED植物灯", "种植架", "绿色蔬菜"]
    mapped = map_detected_to_standard(detected_list, standard_objects)
    print(f"检测到: {detected_list}")
    print(f"映射为: {mapped}")
