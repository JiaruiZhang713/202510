"""
意象检测模块 - 基于给定意象列表进行严格检测
不做归纳，只做检测
"""
import os
import time
import pandas as pd
from pathlib import Path
from typing import List, Optional, Dict
from datetime import datetime
from vision_model_pipeline import call_vision_model


def get_strict_detection_prompt(object_list: List[str]) -> str:
    """
    生成严格检测的prompt（限定在给定意象中检测）
    
    参数:
        object_list: 要检测的意象列表
    
    返回:
        str: 检测prompt
    """
    objects_str = "、".join(object_list)
    
    prompt = f"""请仔细观察这张图片，判断以下事物是否在图片中出现。

待检测事物列表：
{objects_str}

要求：
1. 只在上述列表中进行判断
2. 对于出现的事物，输出事物名称
3. 用逗号分隔，不要编号
4. 如果列表中的事物都没有出现，输出"无"

直接输出出现的事物："""
    
    return prompt


def detect_objects_in_image(
    image_path: str,
    object_list: List[str],
    model_names: List[str],
    verbose: bool = False
) -> Dict[str, List[str]]:
    """
    检测单张图片中的意象（基于给定列表）
    
    参数:
        image_path: 图片路径
        object_list: 要检测的意象列表
        model_names: 使用的模型列表
        verbose: 是否显示详细信息
    
    返回:
        Dict[str, List[str]]: {object: [检测到该意象的模型列表]}
    
    示例:
        result = detect_objects_in_image(
            "image.jpg",
            ["大棚", "LED灯", "植物"],
            ["qwen3vl", "deepseekvl2"]
        )
        # 返回: {"大棚": ["qwen3vl", "deepseekvl2"], "LED灯": ["qwen3vl"], "植物": ["qwen3vl", "deepseekvl2"]}
    """
    prompt = get_strict_detection_prompt(object_list)
    object_detections = {object: [] for object in object_list}
    
    for model_name in model_names:
        try:
            response = call_vision_model(
                model_name=model_name,
                image_path=image_path,
                prompt=prompt,
                stream=False,
                enable_thinking=False
            )
            
            # 解析响应
            if response and response.strip() and response.strip() != "无":
                detected = []
                for item in response.replace('、', ',').split(','):
                    item = item.strip().lstrip('0123456789.、 ')
                    if item in object_list:
                        detected.append(item)
                
                # 记录检测结果
                for object in detected:
                    object_detections[object].append(model_name)
                
                if verbose:
                    print(f"  {model_name}: 检测到 {len(detected)} 个 -> {', '.join(detected)}")
            else:
                if verbose:
                    print(f"  {model_name}: 未检测到任何意象")
        
        except Exception as e:
            if verbose:
                print(f"  {model_name}: 失败 - {e}")
    
    return object_detections


def batch_detect_with_given_objects(
    image_paths: List[str],
    object_list: List[str],
    model_names: List[str],
    detection_mode: str = "models",
    output_file: Optional[str] = None,
    verbose: bool = True
) -> pd.DataFrame:
    """
    批量检测图片（基于给定的意象列表，不做归纳）
    
    这是模式1: 严格检测模式
    
    参数:
        image_paths: 图片路径列表
        object_list: 要检测的意象列表（固定，不会动态扩展）
        model_names: 使用的模型列表
        detection_mode: 显示模式
                       - "boolean": ✓/✗
                       - "models": ✓(qwen3vl,deepseek)
                       - "confidence": 2/3
        output_file: 输出文件路径
        verbose: 是否显示详细信息
    
    返回:
        pd.DataFrame: 检测结果表格
    
    示例:
        df = batch_detect_with_given_objects(
            image_paths=["img1.jpg", "img2.jpg"],
            object_list=["大棚", "LED灯", "植物"],
            model_names=["qwen3vl", "deepseekvl2"]
        )
    """
    if verbose:
        print("=" * 70)
        print("🎯 严格检测模式（基于给定意象列表）")
        print("=" * 70)
        print(f"图片数量: {len(image_paths)}")
        print(f"意象列表: {', '.join(object_list)}")
        print(f"使用模型: {', '.join(model_names)}")
        print(f"显示模式: {detection_mode}")
        print("=" * 70)
    
    results = []
    
    for idx, img_path in enumerate(image_paths):
        img_name = Path(img_path).name
        
        if verbose:
            print(f"\n[{idx+1}/{len(image_paths)}] 处理: {img_name}")
        
        # 检测该图片中的意象
        object_detections = detect_objects_in_image(
            image_path=img_path,
            object_list=object_list,
            model_names=model_names,
            verbose=verbose
        )
        
        # 构建表格行
        row = {"图片标题": img_name}
        
        for object in object_list:
            detected_models = object_detections[object]
            
            if detection_mode == "boolean":
                row[object] = "✓" if detected_models else "✗"
            
            elif detection_mode == "models":
                if not detected_models:
                    row[object] = "✗"
                elif len(detected_models) == len(model_names):
                    row[object] = "✓"
                else:
                    # 简化模型名
                    # short_names = [m.replace('qwen3vl', 'qwen').replace('deepseekvl2', 'deep') 
                    #                for m in detected_models]
                    row[object] = f"✓({','.join(detected_models)})"
            
            elif detection_mode == "confidence":
                row[object] = f"{len(detected_models)}/{len(model_names)}"
        
        results.append(row)
    
    # 创建DataFrame
    df = pd.DataFrame(results)
    
    # 保存文件
    if output_file:
        if output_file.endswith('.xlsx'):
            df.to_excel(output_file, index=False, engine='openpyxl')
        else:
            df.to_csv(output_file, index=False, encoding='utf-8-sig')
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"💾 结果已保存到: {output_file}")
            print(f"{'='*70}")
    
    return df


def batch_detect_with_summarized_objects(
    image_paths: List[str],
    model_names: List[str],
    max_objects: int = 20,
    detection_mode: str = "models",
    output_file: Optional[str] = None,
    verbose: bool = True
) -> tuple[pd.DataFrame, List[str]]:
    """
    批量检测图片（先归纳意象，再严格检测）
    
    这是模式2: 归纳+检测模式
    
    参数:
        image_paths: 图片路径列表
        model_names: 使用的模型列表
        max_objects: 最多归纳多少个意象
        detection_mode: 显示模式
        output_file: 输出文件路径
        verbose: 是否显示详细信息
    
    返回:
        (DataFrame, List[str]): 检测结果表格和归纳的意象列表
    
    工作流程:
        1. 第一轮：收集识别结果，使用LLM归纳意象列表（去除同义词）
        2. 第二轮：基于归纳的意象列表，严格检测每张图片
    """
    from object_summarizer import batch_summarize_objects
    
    if verbose:
        print("=" * 70)
        print("🔍 归纳+检测模式")
        print("=" * 70)
        print(f"第一阶段: 归纳意象列表")
        print(f"第二阶段: 基于归纳结果严格检测")
        print("=" * 70)
    
    # 阶段1: 归纳意象
    if verbose:
        print("\n" + "=" * 70)
        print("📋 阶段1: 归纳意象列表")
        print("=" * 70)
    
    object_list = batch_summarize_objects(
        image_paths=image_paths,
        model_names=model_names,
        max_objects=max_objects,
        verbose=verbose
    )
    
    if not object_list:
        print("❌ 意象归纳失败")
        return pd.DataFrame(), []
    
    # 阶段2: 严格检测
    if verbose:
        print("\n" + "=" * 70)
        print("🎯 阶段2: 基于归纳结果进行严格检测")
        print("=" * 70)
    
    df = batch_detect_with_given_objects(
        image_paths=image_paths,
        object_list=object_list,
        model_names=model_names,
        detection_mode=detection_mode,
        output_file=output_file,
        verbose=verbose
    )
    
    return df, object_list


if __name__ == "__main__":
    # 测试示例
    import os
    
    if not os.getenv("DASHSCOPE_API_KEY"):
        print("请设置 DASHSCOPE_API_KEY 环境变量")
        exit(1)
    
    print("意象检测模块测试\n")
    
    # 测试图片
    test_images = [
        "/data1/project_data/大棚样本 2/大棚样本/154.jpg",
    ]
    
    # 过滤存在的图片
    test_images = [img for img in test_images if os.path.exists(img)]
    
    if not test_images:
        print("测试图片不存在")
        exit(1)
    
    # 测试: 严格检测模式
    print("=" * 50)
    print("测试: 严格检测模式")
    print("=" * 50)
    
    given_objects = ["大棚", "LED灯", "植物", "种植架", "山", "水"]
    
    df = batch_detect_with_given_objects(
        image_paths=test_images,
        object_list=given_objects,
        model_names=["qwen3vl"],
        detection_mode="models",
        verbose=True
    )
    
    print("\n结果:")
    print(df)
