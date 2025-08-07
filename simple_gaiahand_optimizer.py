import argparse
import os
import torch
import torch.nn.functional as F
from tqdm import tqdm, trange
import numpy as np
import plotly.graph_objects as go
import trimesh as tm
from pytorch3d import transforms

from utils.HandModel import get_hand_model
from utils.ObjectModels import get_object_model, SphereModel
from utils.Losses import FCLoss
from utils.PhysicsGuide import PhysicsGuide
from utils.utils_3d import *
from utils.visualize_plotly import *
from utils.EMA import EMA
from gaia_hand_consts import get_contact_pool, contact_groups


def parse_args():
    parser = argparse.ArgumentParser(description='简化的GaiaHand单物体抓取优化')
    
    # 基本设置
    parser.add_argument('--batch_size', default=100, type=int, help='批处理大小')
    parser.add_argument('--max_physics', default=4000, type=int, help='优化步数')
    parser.add_argument('--max_refine', default=1000, type=int, help='精细化步数')
    
    # 手部设置
    parser.add_argument('--hand_model', default='gaiahand', type=str, help='手部模型')
    parser.add_argument('--n_contact', default=4, type=int, help='接触点数量')
    parser.add_argument('--contact_group', type=int, default=0, help='接触点组')
    
    # 物体设置
    parser.add_argument('--object_model', default='cube', type=str, help='物体类型')
    parser.add_argument('--object_scale', default=1.0, type=float, help='物体缩放')
    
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
    
    # 输出设置
    parser.add_argument('--output_dir', default='simple_results', type=str, help='输出目录')
    parser.add_argument('--viz', action='store_true', help='是否可视化')
    parser.add_argument('--levitate', action='store_true', help='悬浮物体')
    
    return parser.parse_args()


def simple_synthesis(args):
    """
    简化的抓取合成主函数，严格按照run.py的结构
    """
    print(f"开始简化的GaiaHand单物体抓取优化")
    print(f"  手部模型: {args.hand_model}")
    print(f"  物体模型: {args.object_model}")
    print(f"  批处理大小: {args.batch_size}")
    print(f"  接触点数: {args.n_contact}")
    
    # 设置设备
    args.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    
    # 初始化接触点池
    contact_group = contact_groups[args.contact_group]
    contact_pools = [torch.tensor(get_contact_pool(g), dtype=torch.long, device=args.device) for g in contact_group][:1]  # 只取第一个，因为是单物体
    
    print("> 加载模型...")
    # 初始化手部模型
    hand_model = get_hand_model(args.hand_model, args.batch_size, device=args.device)
    
    # 初始化物理引导器
    physics_guide = PhysicsGuide(hand_model, args)
    
    # 初始化物体模型
    if args.object_model == "sphere":
        # 为球体创建半径张量
        radius = torch.ones([args.batch_size], dtype=torch.float32, device=args.device) * args.object_scale * 0.05  # 5cm球体
        object_model = SphereModel(args.object_model, radius, args.batch_size, device=args.device)
    else:
        object_model = get_object_model(args.object_model, args.batch_size, scale=args.object_scale, device=args.device)
    
    physics_guide.append_object(object_model)
    
    print(f"  + 手部: {args.hand_model} ({hand_model.num_links} links, {hand_model.num_contacts} contacts, {hand_model.n_pts} points)")
    print(f"  + 接触组: {contact_group}")
    print(f"  + 物体: {args.object_model}")
    
    # 能量计算函数
    def sum_energy(new_fc_error, new_sf_dist, new_pntr, new_hprior):
        new_energy = 0
        new_energy = new_energy + new_fc_error * args.fc_error_weight
        new_energy = new_energy + new_sf_dist * args.sf_dist_weight
        new_energy = new_energy + new_pntr * args.pen_weight
        new_energy = new_energy + new_hprior * args.hprior_weight
        return new_energy
    
    print("> 初始化手部...")
    # 初始化手部姿态
    q = hand_model.random_handcode(args.batch_size, table_top=True)
    
    # 初始化接触点索引 - 按照run.py的方式
    cpi = []
    for i_contact_set, contact_pool in enumerate(contact_pools):
        _contact_pool = contact_pool.unsqueeze(0).tile([args.batch_size, 1])
        cpi_i = torch.randint(0, len(contact_pool), [args.batch_size, args.n_contact], device=args.device, dtype=torch.long)
        contacts = torch.gather(_contact_pool, 1, cpi_i)
        cpi.append(contacts)
    cpi = torch.stack(cpi, dim=1)  # [batch_size, n_objects, n_contact]
    
    # 初始化接触点权重
    cpw = torch.normal(0, 1, [args.batch_size, 1, args.n_contact, 4], requires_grad=True, device=args.device).float()
    
    print("> 初始化物体...")
    # 初始化物体位置 - 按照run.py的方式
    object_ps = []
    object_rs = []
    n_object_poses = 0
    
    while True:
        # 生成物体位置提议
        proposals_xyz = torch.rand([args.batch_size, 1, 3], device=args.device) * 0.075 - 0.0375
        
        # 设置物体姿态
        if args.object_model == "sphere":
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
        
        # 更新物体位置
        object_model.update_pose(proposals_xyz[:, 0], proposals_rot)
        
        # 检查物体间穿透（对于单物体总是通过）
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
    
    print("> 开始优化...")
    
    # 初始化能量和梯度
    fc_error, sf_dist, pntr, hprior, norm_ali = physics_guide.compute_energy(cpi, cpw, q)
    energy_grad = sum_energy(fc_error, sf_dist, pntr, hprior)
    energy = sum_energy(fc_error, sf_dist, pntr, hprior)
    
    grad_q, grad_w = torch.autograd.grad(energy_grad.sum(), [q, cpw], allow_unused=True)
    
    # 优化循环
    for step in tqdm(range(args.max_physics), desc="优化中"):
        step_size = physics_guide.get_stepsize(step)
        temperature = physics_guide.get_temperature(step)
        new_q = q.clone()
        new_cpi = cpi.clone()
        
        # 计算梯度权重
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
            
            # 输出进度
            if step % 100 == 99:
                print(f"步骤 {step}, 能量: {energy.mean().detach().cpu().numpy():.4f} "
                      + f"FC: {new_fc_error.mean().detach().cpu().numpy():.4f} "
                      + f"PN: {new_pntr.mean().detach().cpu().numpy():.4f} "
                      + f"SD: {(new_sf_dist / args.n_contact).mean().detach().cpu().numpy():.4f} "
                      + f"HP: {new_hprior.mean().detach().cpu().numpy():.4f}")
    
    torch.cuda.empty_cache()
    
    print("> 精细化抓取...")
    # 精细化阶段
    args.sf_dist_weight = 20.0
    q = torch.tensor(q.detach().clone(), requires_grad=True)
    cpw = torch.tensor(cpw.detach().clone(), requires_grad=True)
    optimizer = torch.optim.Adam([{"params": q, "lr": 1e-2}, {"params": cpw, "lr": 1e-1}])
    
    for step in trange(args.max_refine, desc="精细化中"):
        optimizer.zero_grad()
        fc_error, sf_dist, pntr, hprior, norm_ali = physics_guide.compute_energy(cpi, cpw, q)
        energy = sum_energy(fc_error, sf_dist, pntr, hprior).mean()
        energy.backward()
        optimizer.step()
        
        if step % 100 == 99:
            print(f"精细化步骤 {step}, 能量: {energy.mean().detach().cpu().numpy():.4f} "
                  + f"FC: {fc_error.mean().detach().cpu().numpy():.4f} "
                  + f"PN: {pntr.mean().detach().cpu().numpy():.4f} "
                  + f"SD: {(sf_dist / args.n_contact).mean().detach().cpu().numpy():.4f} "
                  + f"HP: {hprior.mean().detach().cpu().numpy():.4f}")
    
    print("> 保存结果...")
    
    # 创建输出目录
    output_path = f"{args.output_dir}/{args.hand_model}-{args.object_model}-{args.n_contact}-{args.batch_size}"
    os.makedirs(output_path, exist_ok=True)
    print(f"输出目录: {output_path}")
    
    # 计算最终能量
    fc_error, sf_dist, pntr, hprior, norm_ali = physics_guide.compute_energy(cpi, cpw, q, reduce=False)
    
    # 确定成功的抓取
    success_criteria = (fc_error.sum(dim=1) < 0.5) & (pntr.sum(dim=1) < 0.02) & (sf_dist.sum(-1).sum(-1) < 0.02)
    success_indices = torch.where(success_criteria)[0]
    print(f"成功的抓取数量: {len(success_indices)}")
    
    # 可视化
    if args.viz and len(success_indices) > 0:
        for i, idx in enumerate(success_indices[:max(5, len(success_indices))]):
            idx = idx.item()
            
            # 更新手部运动学
            hand_model.update_kinematics(q)
            hand_mesh = hand_model.get_meshes_from_q(None, idx, True)
            
            # 获取接触点
            contact_points, _ = hand_model.get_contact_points_and_normal(cpi[idx:idx+1, 0], cpw[idx:idx+1, 0])
            contact_points = contact_points[0].detach().cpu().numpy()
            
            # 获取物体网格
            obj_mesh = object_model.get_obj_mesh(idx)
            
            # 创建可视化
            fig = go.Figure([
                plot_mesh(hand_mesh, name='hand', color='lightpink', opacity=1.0),
                plot_mesh(obj_mesh, name='object', color='lightblue', opacity=1.0),
                plot_point_cloud(contact_points, name='contacts', marker=dict(color='red', size=8))
            ])
            
            fig.write_html(f'{output_path}/grasp_{i}.html')
    
    # 保存统计信息
    with open(f'{output_path}/stats.txt', 'w') as f:
        f.write(f"手部模型: {args.hand_model}\n")
        f.write(f"物体模型: {args.object_model}\n")
        f.write(f"批处理大小: {args.batch_size}\n")
        f.write(f"接触点数: {args.n_contact}\n")
        f.write(f"成功抓取数: {len(success_indices)}\n")
        f.write(f"成功率: {len(success_indices) / args.batch_size * 100:.2f}%\n")
        f.write(f"最终平均能量: {energy.mean().item():.4f}\n")
    
    print(f"结果已保存到: {output_path}")
    return success_indices, q, cpi, cpw


if __name__ == "__main__":
    args = parse_args()
    success_indices, q, cpi, cpw = simple_synthesis(args)
    print("简化优化完成!") 