#!/usr/bin/env python3

"""
为DRO数据集物体训练ODField模型

使用方法：
批量处理：python train_odf_dro.py --dro_path /path/to/dro/data
单个测试：python train_odf_dro.py --test_single ycb/apple --dro_path /path/to/dro/data
"""

import argparse
import os
import torch
import torch.nn.functional as F
from tqdm import tqdm, trange
import numpy as np

from utils.ObjectModels import MeshModel
from utils.ODField import ODField


def get_args():
    parser = argparse.ArgumentParser(description='为DRO数据集物体训练ODField模型')
    
    parser.add_argument('--dro_path', 
                       default='/home/tester/code/dro/data/data_urdf/object',
                       help='DRO数据集路径')
    
    parser.add_argument('--test_single', 
                       type=str,
                       default=None,
                       help='测试单个物体（如：ycb/apple）')
    
    parser.add_argument('--objects', 
                       nargs='+',
                       default=None,
                       help='要处理的物体列表（如：apple cup hammer）')
    
    parser.add_argument('--max_objects', 
                       type=int,
                       default=None,
                       help='最大处理物体数量')
    
    parser.add_argument("--num_pts", default=2048, type=int, help="采样点数")
    parser.add_argument("--obj_scale", default=1.0, type=float, help="物体缩放")
    parser.add_argument("--pts_scale", default=0.15, type=float, help="点云缩放")
    parser.add_argument("--signed", default=True, type=bool, help="是否使用有符号距离")
    parser.add_argument("--n_iter", default=4000, type=int, help="训练迭代次数")
    parser.add_argument("--device", default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help="计算设备")
    
    return parser.parse_args()


def train_odf_for_object(obj_path, obj_name, args):
    """
    为单个物体训练ODField模型
    
    Args:
        obj_path: 物体STL文件路径
        obj_name: 物体名称
        args: 参数配置
    
    Returns:
        bool: 是否训练成功
    """
    
    print(f"开始训练ODField模型: {obj_name}")
    

    # 创建MeshModel（使用物体文件路径）
    mesh = MeshModel(batch_size=1, object_model=obj_path, obj_scale=args.obj_scale, device=args.device)
    field = ODField().to(args.device)
    
    optimizer = torch.optim.Adam(field.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2000, gamma=0.1)
    
    # 训练
    field = train(args, field, mesh, optimizer, scheduler)
    
    # 保存模型
    obj_dir = os.path.dirname(obj_path)
    sd_export_path = os.path.join(obj_dir, "sdfield.pt" if args.signed else "udfield.pt")
    torch.save(field.state_dict(), sd_export_path)
    
    print(f"  ✓ 训练完成，模型已保存到: {sd_export_path}")
    return True
    



def train(args, net, mesh: MeshModel, optimizer, scheduler):
    """训练ODField网络"""
    
    print(f"  开始训练，迭代次数: {args.n_iter}")
    
    for i in trange(args.n_iter, desc="训练进度"):
        optimizer.zero_grad()

        if i % 100 == 0:
            sf_points_base = mesh._sample_pts(args.num_pts)
        if i == 2000:
            args.pts_scale *= 0.8
            
        sp_points = torch.randn([1, args.num_pts, 3], dtype=torch.float32, requires_grad=True, device=args.device) * args.pts_scale
        sf_points = torch.tensor(sf_points_base, dtype=torch.float32, requires_grad=True, device=args.device)
        sf_points = sf_points.clone() + torch.normal(0, 1e-2, sf_points.shape, dtype=torch.float32, device=args.device)
        points = torch.cat([sp_points, sf_points], dim=1)
        
        gt_dist, gt_grad = mesh.distance_gradient(points, signed=args.signed)
        gt_grad = torch.where(torch.isnan(gt_grad), torch.zeros_like(gt_grad, device=gt_grad.device, dtype=torch.float32), gt_grad)

        gt_field = torch.cat([gt_dist.squeeze().unsqueeze(-1), gt_grad.squeeze()], dim=-1).detach()

        pred_field = net(points)
        mserr = ((pred_field - gt_field)**2).mean()
        
        pred_grad = pred_field[..., 1:]
        nmerr = (pred_grad.norm(dim=-1) - 1).abs().mean()
        
        pred_grad = F.normalize(pred_grad, dim=-1)
        alerr = - (gt_grad * pred_grad).mean()
        loss = 10. * mserr + 5. * alerr + 1 * nmerr
        loss.backward()

        optimizer.step()
        scheduler.step()

        if i % 1000 == 0:
            with torch.no_grad():
                pred_grad = pred_field[..., 1:]
                pred_grad = pred_grad / pred_grad.norm(dim=-1, keepdim=True)
                mserr_crit = torch.abs(pred_field - gt_field).mean()
                align_crit = (gt_grad * pred_grad).sum(-1).mean()
                print(f"    Iteration {i}: Dist MSError = {mserr_crit.item():.6f}, Mean Align = {align_crit.item():.6f}")

    return net


def process_single_object(dro_path, test_single, args):
    """处理单个物体"""
    
    dataset, obj_name = test_single.split('/')
    stl_path = os.path.join(dro_path, dataset, obj_name, f"{obj_name}.stl")
    
    if not os.path.exists(stl_path):
        print(f"物体文件不存在: {stl_path}")
        return False
    
    return train_odf_for_object(stl_path, f"{dataset}/{obj_name}", args)


def process_dro_dataset(dro_path, args):
    """批量处理DRO数据集"""
    
    if not os.path.exists(dro_path):
        raise ValueError(f"DRO路径不存在: {dro_path}")
    
    print(f"=== 为DRO数据集训练ODField模型 ===")
    print(f"DRO路径: {dro_path}")
    print(f"设备: {args.device}")
    
    processed_objects = []
    failed_objects = []
    
    # 遍历YCB和ContactDB数据集
    for dataset in ['ycb', 'contactdb']:
        dataset_path = os.path.join(dro_path, dataset)
        if not os.path.exists(dataset_path):
            print(f"跳过不存在的数据集: {dataset}")
            continue
        
        print(f"\n处理{dataset}数据集...")
        
        for obj_name in os.listdir(dataset_path):
            if args.max_objects and len(processed_objects) >= args.max_objects:
                print(f"已处理{args.max_objects}个物体，停止处理")
                break
                
            if args.objects and obj_name not in args.objects:
                continue
            
            obj_dir = os.path.join(dataset_path, obj_name)
            if not os.path.isdir(obj_dir):
                continue
            
            stl_path = os.path.join(obj_dir, f"{obj_name}.stl")
            if not os.path.exists(stl_path):
                print(f"  跳过{obj_name}: STL文件不存在")
                continue
            
            # 检查是否已存在训练好的模型
            sdfield_path = os.path.join(obj_dir, "sdfield.pt" if args.signed else "udfield.pt")
            # if os.path.exists(sdfield_path):
            #     print(f"  跳过{obj_name}: 模型文件已存在")
            #     continue
            
            success = train_odf_for_object(stl_path, f"{dataset}/{obj_name}", args)
            if success:
                processed_objects.append(f"{dataset}/{obj_name}")
            else:
                failed_objects.append(f"{dataset}/{obj_name}")
    
    # 输出统计信息
    print(f"\n=== 训练完成 ===")
    print(f"成功训练: {len(processed_objects)} 个物体")
    print(f"训练失败: {len(failed_objects)} 个物体")
    
    if processed_objects:
        print(f"\n成功训练的物体:")
        for obj in processed_objects:
            print(f"  - {obj}")
    
    if failed_objects:
        print(f"\n失败的物体:")
        for obj in failed_objects:
            print(f"  - {obj}")
    
    return processed_objects, failed_objects


def main():
    args = get_args()
    
    if args.test_single:
        # 测试单个物体
        success = process_single_object(args.dro_path, args.test_single, args)
        if success:
            print("单个物体训练成功")
        else:
            print("单个物体训练失败")
    else:
        # 批量处理
        process_dro_dataset(args.dro_path, args)


if __name__ == "__main__":
    main() 