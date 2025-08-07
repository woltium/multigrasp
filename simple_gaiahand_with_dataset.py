import argparse
import os
import torch
import torch.nn.functional as F
from tqdm import tqdm, trange
import numpy as np
import plotly.graph_objects as go
import trimesh as tm
from pytorch3d import transforms
from datetime import datetime

from utils.HandModel import get_hand_model
from utils.ObjectModels import get_object_model, SphereModel
from utils.Losses import FCLoss
from utils.PhysicsGuide import PhysicsGuide
from utils.utils_3d import *
from utils.visualize_plotly import *
from utils.EMA import EMA
from gaia_hand_consts import get_contact_pool, contact_groups

# 导入配置模块
from config import get_test_config, get_full_config


def convert_to_relative_pose(q_world, object_pos, object_rot):
    """
    将手部的世界坐标位姿转换为相对于物体的位姿
    
    Args:
        q_world: 手部在世界坐标系的位姿 [pos(3) + rot6d(6) + joints(...)]
        object_pos: 物体在世界坐标系的位置 [3]
        object_rot: 物体在世界坐标系的旋转矩阵 [3x3]
    
    Returns:
        q_relative: 手部相对于物体的位姿
    """
    q_relative = q_world.clone()
    
    # 计算手部相对于物体的位置
    hand_pos_world = q_world[:3]
    hand_pos_relative = hand_pos_world - object_pos
    # 转换到物体坐标系（逆变换）
    hand_pos_relative = torch.matmul(object_rot.T, hand_pos_relative)
    q_relative[:3] = hand_pos_relative
    
    # 计算手部相对于物体的旋转
    hand_rot_world = compute_rotation_matrix_from_ortho6d(q_world[3:9].unsqueeze(0))[0]
    # 相对旋转 = 物体旋转^(-1) * 手部旋转
    hand_rot_relative = torch.matmul(object_rot.T, hand_rot_world)
    # 转换回6D表示
    hand_rot6d_relative = compute_ortho6d_from_rotation_matrix(hand_rot_relative.unsqueeze(0))[0]
    q_relative[3:9] = hand_rot6d_relative
    
    # 关节角度保持不变
    # q_relative[9:] 已经是正确的
    
    return q_relative


def parse_args():
    parser = argparse.ArgumentParser(description='基于simple_gaiahand_optimizer的数据集生成器')
    
    # 运行模式选择
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument('--test', action='store_true', help='生成小规模测试数据集')
    mode_group.add_argument('--full', action='store_true', help='生成完整数据集')
    mode_group.add_argument('--single', action='store_true', help='单物体优化模式（类似原始simple_gaiahand_optimizer）')
    
    # 数据源选择
    parser.add_argument('--data_source', default='multigrasp', choices=['multigrasp', 'dro', 'contactdb', 'ycb', 'all'],
                       help='数据源选择: multigrasp/dro/contactdb/ycb/all')
    
    # 单物体模式的参数
    parser.add_argument('--batch_size', default=100, type=int, help='批处理大小')
    parser.add_argument('--max_physics', default=4000, type=int, help='优化步数')
    parser.add_argument('--max_refine', default=1000, type=int, help='精细化步数')
    parser.add_argument('--hand_model', default='gaiahand', type=str, help='手部模型')
    parser.add_argument('--n_contact', default=4, type=int, help='接触点数量')
    parser.add_argument('--contact_group', type=int, default=0, help='接触点组')
    parser.add_argument('--object_model', default='cube', type=str, help='物体类型（单物体模式）')
    parser.add_argument('--object_scale', default=1.0, type=float, help='物体缩放（单物体模式）')
    
    # MCMC参数
    parser.add_argument('--starting_temperature', default=8., type=float)
    parser.add_argument('--contact_switch', default=0.25, type=float)
    parser.add_argument('--temperature_decay', default=0.95, type=float)
    parser.add_argument('--stepsize_period', default=100, type=int)
    parser.add_argument('--annealing_period', default=50, type=int)
    parser.add_argument('--langevin_probability', default=0.85, type=float)
    parser.add_argument('--noise_size', default=0.01, type=float)
    
    # 能量权重
    parser.add_argument('--fc_error_weight', default=1.0, type=float)
    parser.add_argument('--hprior_weight', default=10.0, type=float)
    parser.add_argument('--pen_weight', default=10.0, type=float)
    parser.add_argument('--sf_dist_weight', default=10.0, type=float)
    
    # 成功阈值
    parser.add_argument('--success_fc_threshold', default=0.5, type=float)
    parser.add_argument('--success_pen_threshold', default=0.02, type=float)
    parser.add_argument('--success_sf_threshold', default=0.02, type=float)
    
    # 输出设置
    parser.add_argument('--output_dir', default='simple_results', type=str, help='输出目录')
    parser.add_argument('--viz', action='store_true', help='是否可视化')
    parser.add_argument('--levitate', action='store_true', help='悬浮物体')
    
    args = parser.parse_args()
    
    # 如果指定了--test或--full，使用预设配置
    if args.test or args.full:
        if args.test:
            config = get_test_config(args.data_source)
            print("使用测试配置")
        else:
            config = get_full_config(args.data_source)
            print("使用完整配置")
        
        # 用配置覆盖命令行参数
        for key, value in config.items():
            setattr(args, key, value)
    elif args.single:
        print("使用单物体优化模式")
    else:
        print("请使用 --test, --full 或 --single 选项")
        print("  --test: 生成小规模测试数据集")
        print("  --full: 生成完整数据集")
        print("  --single: 单物体优化模式")
        parser.print_help()
        exit(1)
    
    return args


def generate_diverse_objects(args, device):
    """生成多样化的物体配置"""
    objects = []
    object_names = []
    
    for obj_type in args.object_models:
        if obj_type == 'sphere':
            scale = 1.0
            radius = torch.ones([args.batch_size], dtype=torch.float32, device=device) * scale * 0.05
            obj = SphereModel(obj_type, radius, args.batch_size, device=device)
            objects.append(obj)
            object_names.append(obj_type)
        else:
            scale = 1.0
            obj = get_object_model(obj_type, args.batch_size, scale=scale, device=device)
            objects.append(obj)
            object_names.append(obj_type)
    
    return objects, object_names


def simple_synthesis_single_object(args, object_model, object_name):
    """
    单物体抓取合成，完全基于simple_gaiahand_optimizer.py的逻辑
    """
    print(f"  处理物体: {object_name}")
    
    # 初始化接触点池
    contact_group = contact_groups[args.contact_group]
    contact_pools = [torch.tensor(get_contact_pool(g), dtype=torch.long, device=args.device) for g in contact_group][:1]
    
    # 初始化手部模型
    hand_model = get_hand_model(args.hand_model, args.batch_size, device=args.device)
    
    # 初始化物理引导器
    physics_guide = PhysicsGuide(hand_model, args)
    physics_guide.append_object(object_model)  # 使用正确的方法
    
    # 能量计算函数
    def sum_energy(new_fc_error, new_sf_dist, new_pntr, new_hprior):
        new_energy = 0
        new_energy = new_energy + new_fc_error * args.fc_error_weight
        new_energy = new_energy + new_sf_dist * args.sf_dist_weight
        new_energy = new_energy + new_pntr * args.pen_weight
        new_energy = new_energy + new_hprior * args.hprior_weight
        return new_energy
    
    # 初始化手部姿态
    q = hand_model.random_handcode(args.batch_size, table_top=True)
    
    # 初始化接触点索引
    cpi = []
    for i_contact_set, contact_pool in enumerate(contact_pools):
        _contact_pool = contact_pool.unsqueeze(0).tile([args.batch_size, 1])
        cpi_i = torch.randint(0, len(contact_pool), [args.batch_size, args.n_contact], device=args.device, dtype=torch.long)
        contacts = torch.gather(_contact_pool, 1, cpi_i)
        cpi.append(contacts)
    cpi = torch.stack(cpi, dim=1)
    
    # 初始化接触点权重
    cpw = torch.normal(0, 1, [args.batch_size, 1, args.n_contact, 4], requires_grad=True, device=args.device).float()
    
    # 初始化物体位置
    object_ps = []
    object_rs = []
    n_object_poses = 0
    
    while True:
        proposals_xyz = torch.rand([args.batch_size, 1, 3], device=args.device) * 0.075 - 0.0375
        
        if object_name.startswith('sphere'):
            proposals_xyz[:, 0, 2] = object_model.radius
            proposals_rot = torch.eye(3, device=args.device).unsqueeze(0).repeat([args.batch_size, 1, 1])
        else:
            proposals_rot_i = torch.randint(0, len(object_model.stable_rotations), [args.batch_size], device=args.device, dtype=torch.long)
            proposals_rot = object_model.stable_rotations[proposals_rot_i]
            random_z_rot = torch.rand([args.batch_size], dtype=torch.float32, device=args.device) * 2 * torch.pi
            random_z_rot_axis = F.pad(random_z_rot.unsqueeze(-1), (2, 0), 'constant', 0)
            random_z_rot_mat = transforms.axis_angle_to_matrix(random_z_rot_axis)
            proposals_rot = torch.matmul(random_z_rot_mat, proposals_rot)
            proposals_xyz[:, 0, 2] = object_model.stable_zs[proposals_rot_i]
        
        object_model.update_pose(proposals_xyz[:, 0], proposals_rot)
        
        oo_pen = physics_guide.oo_penetration()
        selected = torch.where(oo_pen < 0.0001)[0]
        n_append = min(len(selected), args.batch_size - n_object_poses)
        n_object_poses += n_append
        selected = selected[:n_append]
        object_ps.append(proposals_xyz[selected].clone())
        object_rs.append(proposals_rot[selected].clone())
        
        if n_object_poses == args.batch_size:
            object_ps = torch.cat(object_ps, dim=0).contiguous()
            object_rs = torch.cat(object_rs, dim=0).contiguous()
            object_model.update_pose(object_ps[:, 0], object_rs)
            break
    
    torch.cuda.empty_cache()
    
    # 初始化能量和梯度
    fc_error, sf_dist, pntr, hprior, norm_ali = physics_guide.compute_energy(cpi, cpw, q)
    energy_grad = sum_energy(fc_error, sf_dist, pntr, hprior)
    energy = sum_energy(fc_error, sf_dist, pntr, hprior)
    
    grad_q, grad_w = torch.autograd.grad(energy_grad.sum(), [q, cpw], allow_unused=True)
    
    # 主优化循环
    for step in tqdm(range(args.max_physics), desc=f"优化{object_name}", leave=False):
        step_size = physics_guide.get_stepsize(step)
        temperature = physics_guide.get_temperature(step)
        new_q = q.clone()
        new_cpi = cpi.clone()
        
        q_grad_weight = max(args.max_physics * 0.8 - step, 0) / args.max_physics * 75 + 25
        ones = torch.arange(0, args.batch_size, device=args.device).long()
        
        # 更新手部参数
        if grad_q is not None:
            grad_q[:, 9:] = grad_q[:, 9:] / (physics_guide.grad_ema_q.average.unsqueeze(0) + 1e-12)
            noise = torch.normal(mean=0, std=args.noise_size, size=new_q.shape, device=args.device, dtype=torch.float) * step_size
            new_q = new_q + (noise - 0.5 * grad_q * step_size * step_size) * physics_guide.joint_mask
        
        # 更新接触点索引
        switch_contact = np.random.rand(1) < args.contact_switch
        if switch_contact:
            for i_contact, contact_pool in enumerate(contact_pools):
                update_indices = torch.randint(0, args.n_contact, size=[args.batch_size], device=args.device)
                update_to = torch.randint(0, contact_pool.shape[0], size=[args.batch_size], device=args.device)
                update_to = contact_pool[update_to]
                new_cpi[ones, i_contact, update_indices.long()] = update_to
        
        # 更新接触点权重
        if grad_w is not None:
            cpw = cpw - 0.5 * grad_w * step_size * step_size
        
        # 计算新能量
        new_fc_error, new_sf_dist, new_pntr, new_hprior, new_norm_ali = physics_guide.compute_energy(new_cpi, cpw, new_q)
        new_energy_grad = sum_energy(new_fc_error, new_sf_dist, new_pntr, new_hprior)
        new_energy = sum_energy(new_fc_error, new_sf_dist, new_pntr, new_hprior)
        
        # 计算新梯度
        new_grad_q, new_grad_w = torch.autograd.grad(new_energy_grad.sum(), [new_q, cpw], allow_unused=True)
        if new_grad_q is not None:
            new_grad_q = new_grad_q * physics_guide.joint_mask
            new_grad_q[:, 3:9] = new_grad_q[:, 3:9] * 10
            new_grad_q[:, 9:] = new_grad_q[:, 9:] * q_grad_weight
        
        # Metropolis-Hastings接受/拒绝
        with torch.no_grad():
            alpha = torch.rand(args.batch_size, device=args.device).float()
            accept = alpha < torch.exp((energy - new_energy) / temperature)
            q[accept] = new_q[accept]
            cpi[accept] = new_cpi[accept]
            energy[accept] = new_energy[accept]
            if grad_q is not None and new_grad_q is not None:
                grad_q[accept] = new_grad_q[accept]
            if grad_w is not None and new_grad_w is not None:
                grad_w[accept] = new_grad_w[accept]
            
            # 更新EMA
            if grad_q is not None:
                physics_guide.grad_ema_q.apply(grad_q[:, 9:] / q_grad_weight)
    
    torch.cuda.empty_cache()
    
    # 精细化阶段
    args.sf_dist_weight = 20.0
    q = torch.tensor(q.detach().clone(), requires_grad=True)
    cpw = torch.tensor(cpw.detach().clone(), requires_grad=True)
    optimizer = torch.optim.Adam([{"params": q, "lr": 1e-2}, {"params": cpw, "lr": 1e-1}])
    
    for step in trange(args.max_refine, desc=f"精细化{object_name}", leave=False):
        optimizer.zero_grad()
        fc_error, sf_dist, pntr, hprior, norm_ali = physics_guide.compute_energy(cpi, cpw, q)
        energy = sum_energy(fc_error, sf_dist, pntr, hprior).mean()
        energy.backward()
        optimizer.step()
    
    # 计算最终能量并过滤成功的抓取
    fc_error, sf_dist, pntr, hprior, norm_ali = physics_guide.compute_energy(cpi, cpw, q, reduce=False)
    
    success_criteria = (
        (fc_error.sum(dim=1) < args.success_fc_threshold) & 
        (pntr.sum(dim=1) < args.success_pen_threshold) & 
        (sf_dist.sum(-1).sum(-1) < args.success_sf_threshold)
    )
    success_indices = torch.where(success_criteria)[0]
    
    # 返回成功的抓取数据和可视化数据
    successful_grasps = []
    viz_data = []
    
    for idx in success_indices:
        # 获取原始的手部位姿
        q_original = q[idx].detach().cpu()
        
        # 获取物体位姿
        object_pos = object_ps[idx, 0].detach().cpu()  # 物体位置
        object_rot = object_rs[idx].detach().cpu()     # 物体旋转矩阵
        
        # 将手部位姿转换为相对于物体的位姿
        q_relative = convert_to_relative_pose(q_original, object_pos, object_rot)
        
        # 保存相对位姿的抓取数据
        successful_grasps.append((q_relative, object_name, args.hand_model))
        
        # 准备可视化数据
        if args.viz:
            hand_model.update_kinematics(q)
            hand_mesh = hand_model.get_meshes_from_q(None, idx, True)
            contact_points, _ = hand_model.get_contact_points_and_normal(cpi[idx:idx+1, 0], cpw[idx:idx+1, 0])
            contact_points = contact_points[0].detach().cpu().numpy()
            obj_mesh = object_model.get_obj_mesh(idx)
            
            viz_data.append({
                'hand_mesh': hand_mesh,
                'obj_mesh': obj_mesh,
                'contact_points': contact_points,
                'object_name': object_name,
                'idx': idx.item()
            })
    
    return successful_grasps, viz_data


def generate_dataset_mode(args):
    """数据集生成模式"""
    print(f"开始生成数据集...")
    print(f"  数据源: {args.data_source}")
    print(f"  目标抓取数: {args.total_grasps}")
    print(f"  批处理大小: {args.batch_size}")
    
    # 设置设备
    args.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    
    # 生成多样化物体
    objects, object_names = generate_diverse_objects(args, args.device)
    
    # 收集所有成功的抓取
    all_metadata = []
    all_viz_data = []
    total_generated = 0
    
    # 为每种物体生成抓取
    pbar_objects = tqdm(zip(objects, object_names), 
                       desc="处理物体", 
                       total=len(objects))
    
    for obj_idx, (object_model, object_name) in enumerate(pbar_objects):
        pbar_objects.set_description(f"处理物体: {object_name}")
        
        # 计算每个物体需要生成的抓取数量
        target_per_object = args.total_grasps // len(objects)
        generated_for_this_object = 0
        
        # 批量生成抓取直到达到目标数量
        batch_count = 0
        pbar_batches = tqdm(desc=f"批次生成({object_name})", 
                           total=target_per_object, 
                           unit="抓取", 
                           leave=False)
        
        while generated_for_this_object < target_per_object and total_generated < args.total_grasps:
            batch_count += 1
            pbar_batches.set_description(f"批次生成({object_name}) - 批次{batch_count}")
            
            successful_grasps, viz_data = simple_synthesis_single_object(args, object_model, object_name)
            
            # 添加成功的抓取到元数据
            all_metadata.extend(successful_grasps)
            all_viz_data.extend(viz_data)
            generated_for_this_object += len(successful_grasps)
            total_generated += len(successful_grasps)
            
            # 更新进度条
            pbar_batches.update(len(successful_grasps))
            pbar_batches.set_postfix({
                '本批次成功': len(successful_grasps),
                '累计': generated_for_this_object,
                '目标': target_per_object,
                '成功率': f'{len(successful_grasps)/args.batch_size*100:.1f}%'
            })
            
            # 如果成功抓取数量少于10，跳到下一个物体
            if len(successful_grasps) < 10:
                tqdm.write(f"    跳过物体 {object_name} (成功抓取数量 {len(successful_grasps)} < 10)")
                break
        
        pbar_batches.close()
        
        # 更新外层进度条
        pbar_objects.set_postfix({
            '总生成数': total_generated,
            '本物体': generated_for_this_object
        })
    
    pbar_objects.close()
    
    print(f"数据集生成完成! 总共生成: {len(all_metadata)} 个成功抓取")
    
    # 保存数据集
    save_dataset(args, all_metadata, object_names)
    
    # 可视化
    if args.viz:
        save_visualizations(args, all_viz_data)


def single_object_mode(args):
    """单物体优化模式（类似原始simple_gaiahand_optimizer）"""
    print(f"开始单物体抓取优化")
    print(f"  手部模型: {args.hand_model}")
    print(f"  物体模型: {args.object_model}")
    print(f"  批处理大小: {args.batch_size}")
    print(f"  接触点数: {args.n_contact}")
    
    # 设置设备
    args.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    
    # 初始化物体模型
    if args.object_model == "sphere":
        radius = torch.ones([args.batch_size], dtype=torch.float32, device=args.device) * args.object_scale * 0.05
        object_model = SphereModel(args.object_model, radius, args.batch_size, device=args.device)
    else:
        object_model = get_object_model(args.object_model, args.batch_size, scale=args.object_scale, device=args.device)
    
    # 执行优化
    successful_grasps, viz_data = simple_synthesis_single_object(args, object_model, args.object_model)
    
    # 创建输出目录
    output_path = f"{args.output_dir}/{args.hand_model}-{args.object_model}-{args.n_contact}-{args.batch_size}"
    os.makedirs(output_path, exist_ok=True)
    
    print(f"成功的抓取数量: {len(successful_grasps)}")
    print(f"成功率: {len(successful_grasps) / args.batch_size * 100:.2f}%")
    
    # 可视化
    if args.viz and len(viz_data) > 0:
        for i, viz in enumerate(viz_data[:5]):  # 只显示前5个
            fig = go.Figure([
                plot_mesh(viz['hand_mesh'], name='hand', color='lightpink', opacity=1.0),
                plot_mesh(viz['obj_mesh'], name='object', color='lightblue', opacity=1.0),
                plot_point_cloud(viz['contact_points'], name='contacts', marker=dict(color='red', size=8))
            ])
            fig.write_html(f'{output_path}/grasp_{i}.html')
            print(f"可视化保存到: {output_path}/grasp_{i}.html")
    
    # 保存统计信息
    with open(f'{output_path}/stats.txt', 'w') as f:
        f.write(f"手部模型: {args.hand_model}\n")
        f.write(f"物体模型: {args.object_model}\n")
        f.write(f"批处理大小: {args.batch_size}\n")
        f.write(f"接触点数: {args.n_contact}\n")
        f.write(f"成功抓取数: {len(successful_grasps)}\n")
        f.write(f"成功率: {len(successful_grasps) / args.batch_size * 100:.2f}%\n")
    
    print(f"结果已保存到: {output_path}")


def save_dataset(args, all_metadata, object_names):
    """保存数据集"""
    # 创建DRO格式的数据集
    dataset = {
        'info': {
            args.hand_model: {
                'robot_name': args.hand_model,
                'num_total': len(all_metadata),
                'num_upper_object': max([len([m for m in all_metadata if m[1] == obj_name]) for obj_name in object_names]) if object_names else 0,
                'num_per_object': {obj_name: len([m for m in all_metadata if m[1] == obj_name]) for obj_name in object_names}
            }
        },
        'metadata': all_metadata
    }
    
    # 创建按日期的子文件夹
    current_date = datetime.now().strftime("%Y%m%d")
    current_time = datetime.now().strftime("%H%M%S")
    date_folder = os.path.join(args.output_dir, current_date)
    output_path = os.path.join(date_folder, f"{args.dataset_name}_{current_time}")
    os.makedirs(output_path, exist_ok=True)
    
    dataset_file = os.path.join(output_path, f"{args.dataset_name}.pt")
    torch.save(dataset, dataset_file)
    
    # 保存统计信息
    stats_file = os.path.join(output_path, "dataset_stats.txt")
    with open(stats_file, 'w') as f:
        f.write(f"基于simple_gaiahand_optimizer的数据集统计\n")
        f.write(f"=" * 40 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"手部模型: {args.hand_model}\n")
        f.write(f"物体类型: {args.object_models}\n")
        f.write(f"总抓取数: {len(all_metadata)}\n")
        f.write(f"批处理大小: {args.batch_size}\n")
        f.write(f"优化步数: {args.max_physics}\n")
        f.write(f"精细化步数: {args.max_refine}\n")
        f.write(f"\n数据格式说明:\n")
        f.write(f"- 手部位姿已转换为相对于物体的位姿\n")
        f.write(f"- 可视化时物体可放置在原点(0,0,0)，手部位姿相对正确\n")
        f.write(f"- 数据格式: (q_relative, object_name, hand_model)\n")
        f.write(f"- q_relative[:3]: 手部相对于物体的位置\n")
        f.write(f"- q_relative[3:9]: 手部相对于物体的旋转(6D)\n")
        f.write(f"- q_relative[9:]: 手部关节角度\n")
        f.write(f"\n各物体抓取数量:\n")
        for obj_name in object_names:
            count = len([m for m in all_metadata if m[1] == obj_name])
            f.write(f"  {obj_name}: {count}\n")
    
    print(f"数据集已保存到: {dataset_file}")
    print(f"统计信息已保存到: {stats_file}")
    print(f"保存路径结构: {args.output_dir}/{current_date}/{args.dataset_name}_{current_time}/")


def save_visualizations(args, all_viz_data):
    """保存可视化结果"""
    if not all_viz_data:
        return
    
    # 创建可视化目录
    current_date = datetime.now().strftime("%Y%m%d")
    current_time = datetime.now().strftime("%H%M%S")
    date_folder = os.path.join(args.output_dir, current_date)
    viz_path = os.path.join(date_folder, f"{args.dataset_name}_{current_time}", "visualizations")
    os.makedirs(viz_path, exist_ok=True)
    
    # 为每个物体保存一些可视化示例
    object_viz_count = {}
    max_viz_per_object = 3
    
    for viz in all_viz_data:
        obj_name = viz['object_name']
        if obj_name not in object_viz_count:
            object_viz_count[obj_name] = 0
        
        if object_viz_count[obj_name] < max_viz_per_object:
            fig = go.Figure([
                plot_mesh(viz['hand_mesh'], name='hand', color='lightpink', opacity=1.0),
                plot_mesh(viz['obj_mesh'], name='object', color='lightblue', opacity=1.0),
                plot_point_cloud(viz['contact_points'], name='contacts', marker=dict(color='red', size=8))
            ])
            
            filename = f"{obj_name}_grasp_{object_viz_count[obj_name]}.html"
            fig.write_html(os.path.join(viz_path, filename))
            object_viz_count[obj_name] += 1
    
    print(f"可视化结果已保存到: {viz_path}")
    print(f"每个物体保存了最多 {max_viz_per_object} 个可视化示例")


if __name__ == "__main__":
    args = parse_args()
    
    if args.test or args.full:
        print(f"模式: {'测试数据集' if args.test else '完整数据集'}")
        print(f"数据源: {args.data_source}")
        print(f"目标抓取数: {args.total_grasps}")
        generate_dataset_mode(args)
    elif args.single:
        print("模式: 单物体优化")
        single_object_mode(args)
    
    print("程序执行完成!") 