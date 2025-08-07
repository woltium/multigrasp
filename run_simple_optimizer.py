#!/usr/bin/env python3
"""
简化的GaiaHand单物体抓取优化器示例运行脚本
"""

import torch
import argparse
from simple_gaiahand_optimizer import simple_synthesis, parse_args


def run_sphere_optimization():
    """运行球体抓取优化示例"""
    print("=" * 60)
    print("球体抓取优化示例")
    print("=" * 60)
    
    # 创建参数
    args = argparse.Namespace(
        batch_size=128,
        max_physics=1000,
        max_refine=300,
        hand_model='gaiahand',
        n_contact=4,
        object_model='sphere',
        object_scale=0.05,  # 5cm半径的球
        noise_size=0.01,
        langevin_probability=0.8,
        output_dir='simple_results',
        viz=True
    )
    
    print(f"配置:")
    print(f"  批处理大小: {args.batch_size}")
    print(f"  优化步数: {args.max_physics}")
    print(f"  精细化步数: {args.max_refine}")
    print(f"  手部模型: {args.hand_model}")
    print(f"  物体模型: {args.object_model} (半径: {args.object_scale}m)")
    print(f"  接触点数: {args.n_contact}")
    
    # 运行优化
    success_indices, q, cpi, cpw = simple_synthesis(args)
    
    return len(success_indices), args.batch_size


def run_cylinder_optimization():
    """运行圆柱体抓取优化示例"""
    print("=" * 60)
    print("圆柱体抓取优化示例")
    print("=" * 60)
    
    # 创建参数
    args = argparse.Namespace(
        batch_size=128,
        max_physics=1500,
        max_refine=500,
        hand_model='gaiahand',
        n_contact=6,
        object_model='cylinder',
        object_scale=1.0,
        noise_size=0.008,
        langevin_probability=0.75,
        output_dir='simple_results',
        viz=True
    )
    
    print(f"配置:")
    print(f"  批处理大小: {args.batch_size}")
    print(f"  优化步数: {args.max_physics}")
    print(f"  精细化步数: {args.max_refine}")
    print(f"  手部模型: {args.hand_model}")
    print(f"  物体模型: {args.object_model}")
    print(f"  接触点数: {args.n_contact}")
    
    # 运行优化
    success_indices, q, cpi, cpw = simple_synthesis(args)
    
    return len(success_indices), args.batch_size


def compare_with_original():
    """与原始方法进行对比"""
    print("=" * 60)
    print("简化方法 vs 原始MCMC方法对比")
    print("=" * 60)
    
    print("简化方法特点:")
    print("  ✓ 基于thirdparty的Langevin动力学")
    print("  ✓ 简单的能量依赖步长和温度")
    print("  ✓ 两阶段优化: optimize + refine")
    print("  ✓ 专注单物体抓取")
    print("  ✓ 更少的参数调节")
    print()
    
    print("原始MCMC方法特点:")
    print("  ✓ 复杂的温度衰减策略")
    print("  ✓ 支持多物体抓取")
    print("  ✓ 更复杂的接触点权重更新")
    print("  ✓ 更多的能量项权重控制")
    print("  ✓ 更精细的关节掩码控制")
    print()
    
    print("简化方法优势:")
    print("  • 更容易理解和修改")
    print("  • 参数调节更简单")
    print("  • 运行速度更快")
    print("  • 代码结构更清晰")
    print()
    
    print("原始方法优势:")
    print("  • 支持复杂多物体场景")
    print("  • 更细粒度的控制")
    print("  • 更多的优化策略")
    print("  • 更丰富的能量项")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='简化优化器示例运行器')
    parser.add_argument('--example', choices=['sphere', 'cylinder', 'compare', 'all'], 
                       default='all', help='运行哪个示例')
    
    args = parser.parse_args()
    
    if args.example in ['sphere', 'all']:
        try:
            success_count, total_count = run_sphere_optimization()
            print(f"\n球体抓取结果: {success_count}/{total_count} ({success_count/total_count*100:.1f}%)")
        except Exception as e:
            print(f"球体抓取示例运行失败: {e}")
    
    if args.example in ['cylinder', 'all']:
        try:
            success_count, total_count = run_cylinder_optimization()
            print(f"\n圆柱体抓取结果: {success_count}/{total_count} ({success_count/total_count*100:.1f}%)")
        except Exception as e:
            print(f"圆柱体抓取示例运行失败: {e}")
    
    
    print("\n" + "=" * 60)
    print("运行完成!")
    print("=" * 60)
    print("\n使用说明:")
    print("  1. 直接运行简化优化器:")
    print("     python simple_gaiahand_optimizer.py --object_model sphere --viz")
    print()
    print("  2. 自定义参数:")
    print("     python simple_gaiahand_optimizer.py \\")
    print("       --batch_size 256 \\")
    print("       --max_physics 2000 \\")
    print("       --n_contact 6 \\")
    print("       --object_model cylinder \\")
    print("       --viz")
    print()
    print("  3. 查看结果:")
    print("     结果保存在 simple_results/ 目录下")
    print("     包含可视化HTML文件和统计信息")


if __name__ == "__main__":
    main() 