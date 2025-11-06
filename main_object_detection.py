"""
意象检测主程序
提供两种检测模式的统一入口
"""
import os
import glob
from typing import List, Optional
from object_detector import batch_detect_with_given_objects, batch_detect_with_summarized_objects
from object_summarizer import batch_summarize_objects


def main_mode1_strict_detection():
    """
    模式1: 严格检测模式
    
    特点:
    - 基于给定的意象列表进行检测
    - 不做归纳，不会动态扩展意象
    - 速度快，结果可控
    - 适合：已知要检测什么事物
    """
    print("=" * 70)
    print("🎯 模式1: 严格检测模式")
    print("=" * 70)
    
    # 配置
    image_folder = "/data1/project_data/大棚样本 2/大棚样本"
    image_paths = glob.glob(os.path.join(image_folder, "*.jpg"))[:10]
    
    # 给定要检测的意象列表（不会改变）
    object_list = [
        "大棚",
        "LED灯",
        "植物",
        "种植架",
        "通风设备",
        "灌溉系统",
        "温控设备",
    ]
    
    models = ["qwen3vl", "deepseekvl2"]
    detection_mode = "models"  # "boolean", "models", "confidence"
    output_file = "strict_detection_results.csv"
    
    print(f"\n配置:")
    print(f"  图片数量: {len(image_paths)}")
    print(f"  意象列表: {', '.join(object_list)}")
    print(f"  使用模型: {', '.join(models)}")
    print(f"  显示模式: {detection_mode}")
    print("\n" + "=" * 70)
    
    # 执行检测
    df = batch_detect_with_given_objects(
        image_paths=image_paths,
        object_list=object_list,
        model_names=models,
        detection_mode=detection_mode,
        output_file=output_file,
        verbose=True
    )
    
    # 结果展示
    print("\n" + "=" * 70)
    print("📊 检测结果")
    print("=" * 70)
    print(df.to_string(max_colwidth=30))
    
    # 统计
    print("\n" + "=" * 70)
    print("📈 统计信息")
    print("=" * 70)
    for object in object_list:
        count = df[object].apply(lambda x: bool(x and x != "✗")).sum()
        percentage = (count / len(df)) * 100
        print(f"  {object}: {count}/{len(df)} ({percentage:.1f}%)")
    
    print(f"\n✅ 完成! 结果已保存到: {output_file}")


def main_mode2_summarize_only():
    """
    模式2a: 仅归纳意象
    
    特点:
    - 只归纳意象列表，不做检测
    - 不返回表格，只返回意象列表
    - 适合：探索性分析，了解图片中有哪些事物
    """
    print("=" * 70)
    print("📋 模式2a: 仅归纳意象列表")
    print("=" * 70)
    
    # 配置
    image_folder = "/data1/project_data/大棚样本 2/大棚样本"
    image_paths = glob.glob(os.path.join(image_folder, "*.jpg"))[:10]
    
    models = ["qwen3vl", "deepseekvl2"]
    max_objects = 20
    
    print(f"\n配置:")
    print(f"  图片数量: {len(image_paths)}")
    print(f"  使用模型: {', '.join(models)}")
    print(f"  最多归纳: {max_objects} 个意象")
    print("\n" + "=" * 70)
    
    # 归纳意象
    object_list = batch_summarize_objects(
        image_paths=image_paths,
        model_names=models,
        max_objects=max_objects,
        verbose=True
    )
    
    # 保存意象列表
    output_file = "summarized_objects.txt"
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(object_list))
    
    print(f"\n✅ 完成! 意象列表已保存到: {output_file}")
    print(f"\n您可以基于这个列表进行后续的严格检测")


def main_mode3_summarize_then_detect():
    """
    模式2b: 归纳+检测模式
    
    特点:
    - 第一轮：归纳意象列表（LLM去除同义词）
    - 第二轮：基于归纳的列表严格检测
    - 适合：既要探索也要检测
    
    两阶段流程:
        阶段1: 所有模型识别所有图片 → LLM归纳意象 → 得到去重的意象列表
        阶段2: 基于意象列表，严格检测每张图片
    """
    print("=" * 70)
    print("🔍 模式2b: 归纳+检测模式（两阶段）")
    print("=" * 70)
    
    # 配置
    image_folder = "/data1/project_data/大棚样本 2/大棚样本"
    image_paths = glob.glob(os.path.join(image_folder, "*.jpg"))[:10]
    
    models = ["qwen3vl", "deepseekvl2"]
    max_objects = 20
    detection_mode = "models"
    output_file = "summarize_detect_results.csv"
    
    print(f"\n配置:")
    print(f"  图片数量: {len(image_paths)}")
    print(f"  使用模型: {', '.join(models)}")
    print(f"  最多归纳: {max_objects} 个意象")
    print(f"  显示模式: {detection_mode}")
    print("\n" + "=" * 70)
    
    # 执行两阶段检测
    df, object_list = batch_detect_with_summarized_objects(
        image_paths=image_paths,
        model_names=models,
        max_objects=max_objects,
        detection_mode=detection_mode,
        output_file=output_file,
        verbose=True
    )
    
    # 结果展示
    print("\n" + "=" * 70)
    print("📊 检测结果")
    print("=" * 70)
    print(df.to_string(max_colwidth=30))
    
    # 统计
    print("\n" + "=" * 70)
    print("📈 统计信息")
    print("=" * 70)
    print(f"归纳的意象: {', '.join(object_list)}")
    print(f"\n各意象出现频率:")
    for object in object_list:
        if object in df.columns:
            count = df[object].apply(lambda x: bool(x and x != "✗")).sum()
            percentage = (count / len(df)) * 100
            print(f"  {object}: {count}/{len(df)} ({percentage:.1f}%)")
    
    print(f"\n✅ 完成! 结果已保存到: {output_file}")


if __name__ == "__main__":
    import sys
    
    # 检查API密钥
    if not os.getenv("DASHSCOPE_API_KEY"):
        print("❌ 错误: 未设置DASHSCOPE_API_KEY环境变量")
        print("请运行: export DASHSCOPE_API_KEY='your-key-here'")
        exit(1)
    if not os.getenv("SILICONFLOW_API_KEY"):
        print("❌ 错误: 未设置SILICONFLOW_API_KEY环境变量")
        print("请运行: export SILICONFLOW_API_KEY='your-key-here'")
        exit(1)
    
    # 选择模式
    print("\n" + "=" * 70)
    print("意象检测工具 - 请选择模式")
    print("=" * 70)
    print("1. 严格检测模式 - 基于给定意象列表检测")
    print("2. 仅归纳模式 - 只归纳意象列表，不检测")
    print("3. 归纳+检测模式 - 先归纳再检测（推荐）")
    print("=" * 70)
    
    choice = input("\n请输入模式编号 (1/2/3，直接回车默认为3): ").strip()
    
    if not choice:
        choice = "3"
    
    print()
    
    if choice == "1":
        main_mode1_strict_detection()
    elif choice == "2":
        main_mode2_summarize_only()
    elif choice == "3":
        main_mode3_summarize_then_detect()
    else:
        print(f"❌ 无效的选择: {choice}")
        print("请输入 1, 2 或 3")
