import argparse
import os
import torch
import torch.nn.functional as F
from tqdm import tqdm, trange
import numpy as np
import trimesh as tm
from pytorch3d import transforms
from datetime import datetime
import glob
import json
# 添加多进程和多GPU支持
import multiprocessing as mp
from multiprocessing import Process, Queue
import torch.multiprocessing as tmp

from utils.HandModel import get_hand_model
from utils.ObjectModels import get_object_model, SphereModel
from utils.Losses import FCLoss
from utils.PhysicsGuide import PhysicsGuide
from utils.utils_3d import *
from utils.visualize_plotly import *
from utils.EMA import EMA
from gaia_hand_consts import get_contact_pool, contact_groups

# 导入配置模块
from config import get_test_config, get_full_config, create_args_from_config


def get_available_gpus():
    """获取可用的GPU数量和ID"""
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        gpu_ids = list(range(gpu_count))
        print(f"发现 {gpu_count} 个可用GPU: {gpu_ids}")
        return gpu_count, gpu_ids
    else:
        print("没有可用的GPU，将使用CPU")
        return 0, []


def setup_gpu_for_process(gpu_id):
    """为进程设置特定的GPU"""
    if gpu_id >= 0:
        torch.cuda.set_device(gpu_id)
        device = torch.device(f'cuda:{gpu_id}')
        print(f"进程 {os.getpid()} 使用 GPU {gpu_id}")
    else:
        device = torch.device('cpu')
        print(f"进程 {os.getpid()} 使用 CPU")
    return device


def process_objects_on_gpu(gpu_id, object_subset, args, result_queue, output_path):
    """在指定GPU上处理物体子集"""
    try:
        # 设置GPU
        device = setup_gpu_for_process(gpu_id)
        args.device = device
        
        # 初始化手部模型
        hand_model = get_hand_model(args.hand_model, args.batch_size, device=device)
        physics_guide = PhysicsGuide(hand_model, args)
        
        # 处理分配给这个GPU的物体
        processed_objects = []
        
        for object_name in object_subset:
            print(f"GPU {gpu_id}: 开始处理物体 {object_name}")
            
            # 创建物体模型
            if object_name == 'sphere':
                radius = torch.ones([args.batch_size], dtype=torch.float32, device=device) * 0.05
                object_model = SphereModel(object_name, radius, args.batch_size, device=device)
            else:
                object_model = get_object_model(object_name, args.batch_size, scale=1.0, device=device)
            
            # 更新物理引导器中的物体
            physics_guide.object_models = []  
            physics_guide.is_sphere = []      
            physics_guide.append_object(object_model)
            
            # 生成抓取
            successful_grasps = optimize_grasps_batch(
                args, hand_model, physics_guide, object_model, object_name, args.grasps_per_object
            )
            
            # 直接在子进程中保存文件，避免通过队列传递PyTorch张量
            save_object_result(output_path, object_name, successful_grasps, args)
            processed_objects.append(object_name)
            
            print(f"GPU {gpu_id}: 完成物体 {object_name}，生成 {len(successful_grasps)} 个抓取")
            
            # 清理GPU内存
            torch.cuda.empty_cache()
        
        # 只传递处理完成的物体名称列表，而不是实际的张量数据
        result_queue.put((gpu_id, processed_objects))
        
    except Exception as e:
        print(f"GPU {gpu_id} 处理时出错: {e}")
        import traceback
        traceback.print_exc()
        result_queue.put((gpu_id, []))


def parse_args():
    parser = argparse.ArgumentParser(description='生成符合DRO-Grasp预训练需求的GaiaHand数据集')
    
    # 运行模式选择
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument('--test', action='store_true', help='生成小规模测试数据集')
    mode_group.add_argument('--full', action='store_true', help='生成完整数据集')
    
    # 数据源选择
    parser.add_argument('--data_source', default='multigrasp', choices=['multigrasp', 'dro', 'contactdb', 'ycb', 'all'],
                       help='数据源选择: multigrasp/dro/contactdb/ycb/all')
    
    # 新增：继续模式相关参数
    parser.add_argument('--resume', action='store_true', help='从之前的保存文件重新开始')
    parser.add_argument('--resume_dir', type=str, default=None, help='指定要继续的目录路径')
    
    # 新增：每个物体的固定抓取数量
    parser.add_argument('--grasps_per_object', type=int, default=None, help='每个物体生成的固定抓取数量')
    
    # 新增：多GPU支持
    parser.add_argument('--use_all_gpus', action='store_true', help='使用所有可用的GPU进行并行处理')
    parser.add_argument('--gpu_ids', type=int, nargs='+', default=None, help='指定要使用的GPU ID，例如 --gpu_ids 0 1 2')
    parser.add_argument('--single_gpu', action='store_true', help='强制使用单GPU模式')
    
    args = parser.parse_args()
    
    # 如果指定了--test或--full，使用预设配置
    if args.test or args.full:
        if args.test:
            config = get_test_config(args.data_source)
        else:
            config = get_full_config(args.data_source)
        
        # 用配置覆盖命令行参数
        for key, value in config.items():
            setattr(args, key, value)
    else:
        # 如果没有指定模式，提示用户使用--test或--full
        print("请使用 --test 或 --full 选项来生成数据集")
        print("  --test: 生成小规模测试数据集")
        print("  --full: 生成完整数据集")
        print("  --data_source: 可选择数据源 (multigrasp/dro/contactdb/ycb/all)")
        print("  --resume: 从之前的保存文件重新开始")
        print("  --resume_dir: 指定要继续的目录路径")
        print("  --grasps_per_object: 每个物体生成的固定抓取数量")
        print("  --use_all_gpus: 使用所有可用的GPU进行并行处理")
        print("  --gpu_ids: 指定要使用的GPU ID，例如 --gpu_ids 0 1 2")
        print("  --single_gpu: 强制使用单GPU模式")
        print("\n多GPU使用示例:")
        print("  python generate_dro_dataset.py --test --use_all_gpus  # 使用所有GPU")
        print("  python generate_dro_dataset.py --test --gpu_ids 0 1  # 使用GPU 0和1")
        print("  python generate_dro_dataset.py --test --single_gpu   # 强制单GPU")
        parser.print_help()
        exit(1)
    
    # 如果指定了每个物体的固定抓取数量，使用该值
    if args.grasps_per_object is not None:
        args.grasps_per_object = args.grasps_per_object
    else:
        # 否则根据总抓取数和物体数量计算
        args.grasps_per_object = args.total_grasps // len(args.object_models)
    
    return args


def find_resume_directory(args):
    """查找可以继续的目录"""
    if args.resume_dir is not None:
        if os.path.exists(args.resume_dir):
            return args.resume_dir
        else:
            print(f"指定的继续目录不存在: {args.resume_dir}")
            return None
    
    # 自动查找最新的目录
    base_dir = args.output_dir
    if not os.path.exists(base_dir):
        print(f"输出目录不存在: {base_dir}")
        return None
    
    # 查找所有日期文件夹
    date_folders = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d)) and d.isdigit()]
    if not date_folders:
        print("没有找到可以继续的目录")
        return None
    
    # 找到最新的日期文件夹
    latest_date = max(date_folders)
    date_path = os.path.join(base_dir, latest_date)
    
    # 在该日期文件夹中找到最新的时间文件夹
    time_folders = [d for d in os.listdir(date_path) if os.path.isdir(os.path.join(date_path, d))]
    if not time_folders:
        print(f"在日期文件夹 {latest_date} 中没有找到时间文件夹")
        return None
    
    latest_time = max(time_folders)
    resume_path = os.path.join(date_path, latest_time)
    
    print(f"找到最新的保存目录: {resume_path}")
    return resume_path


def load_existing_results(resume_path):
    """加载已有的结果"""
    existing_results = {}
    completed_objects = set()
    
    # 查找所有单个物体的保存文件
    object_files = glob.glob(os.path.join(resume_path, "object_*.pt"))
    
    for obj_file in object_files:
        try:
            data = torch.load(obj_file)
            object_name = data['object_name']
            grasps = data['grasps']
            existing_results[object_name] = grasps
            completed_objects.add(object_name)
            print(f"加载已有结果: {object_name} ({len(grasps)} 个抓取)")
        except Exception as e:
            print(f"加载文件 {obj_file} 时出错: {e}")
    
    # 加载进度信息
    progress_file = os.path.join(resume_path, "progress.json")
    progress_info = {}
    if os.path.exists(progress_file):
        try:
            with open(progress_file, 'r') as f:
                progress_info = json.load(f)
            print(f"加载进度信息: {progress_info}")
        except Exception as e:
            print(f"加载进度信息时出错: {e}")
    
    return existing_results, completed_objects, progress_info


def save_object_result(output_path, object_name, grasps, args):
    """保存单个物体的结果"""
    # 确保输出目录存在
    os.makedirs(output_path, exist_ok=True)
    
    # 处理物体名称中的特殊字符，将斜杠替换为下划线
    safe_object_name = object_name.replace('/', '_').replace('\\', '_')
    
    object_data = {
        'object_name': object_name,  # 保持原始名称
        'grasps': grasps,
        'hand_model': args.hand_model,
        'generated_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'num_grasps': len(grasps)
    }
    
    # 保存单个物体的数据，使用安全的文件名
    object_file = os.path.join(output_path, f"object_{safe_object_name}.pt")
    torch.save(object_data, object_file)
    
    print(f"保存物体 {object_name} 的结果到: {object_file} ({len(grasps)} 个抓取)")


def save_progress(output_path, completed_objects, total_objects, args):
    """保存进度信息"""
    # 过滤掉不能JSON序列化的对象
    serializable_args = {}
    for key, value in vars(args).items():
        try:
            # 尝试序列化该值
            json.dumps(value)
            serializable_args[key] = value
        except (TypeError, ValueError):
            # 如果不能序列化，转换为字符串或跳过
            if hasattr(value, '__str__'):
                serializable_args[key] = str(value)
            else:
                serializable_args[key] = f"<不可序列化的对象: {type(value).__name__}>"
    
    progress_info = {
        'completed_objects': list(completed_objects),
        'total_objects': total_objects,
        'completion_rate': len(completed_objects) / total_objects,
        'last_update': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'args': serializable_args
    }
    
    progress_file = os.path.join(output_path, "progress.json")
    with open(progress_file, 'w') as f:
        json.dump(progress_info, f, indent=2)
    
    print(f"保存进度信息: {len(completed_objects)}/{total_objects} 个物体完成")


def merge_all_results(output_path, object_names, args):
    """合并所有物体的结果"""
    all_metadata = []
    per_object_count = {}
    
    for object_name in object_names:
        # 处理物体名称中的特殊字符，与save_object_result保持一致
        safe_object_name = object_name.replace('/', '_').replace('\\', '_')
        object_file = os.path.join(output_path, f"object_{safe_object_name}.pt")
        
        if os.path.exists(object_file):
            try:
                data = torch.load(object_file)
                grasps = data['grasps']
                all_metadata.extend(grasps)
                per_object_count[object_name] = len(grasps)
                print(f"合并物体 {object_name}: {len(grasps)} 个抓取")
            except Exception as e:
                print(f"合并物体 {object_name} 时出错: {e}")
                per_object_count[object_name] = 0
        else:
            print(f"物体 {object_name} 的文件不存在: {object_file}")
            per_object_count[object_name] = 0
    
    # 创建最终的数据集
    dataset = {
        'info': {
            args.hand_model: {
                'robot_name': args.hand_model,
                'num_total': len(all_metadata),
                'num_upper_object': max(per_object_count.values()) if per_object_count else 0,
                'num_per_object': per_object_count
            }
        },
        'metadata': all_metadata
    }
    
    # 保存最终数据集
    dataset_file = os.path.join(output_path, f"{args.dataset_name}.pt")
    torch.save(dataset, dataset_file)
    
    print(f"最终数据集已保存到: {dataset_file}")
    print(f"总计 {len(all_metadata)} 个抓取")
    
    return dataset_file


def generate_diverse_objects(args, device):
    """生成多样化的物体配置"""
    objects = []
    object_names = []
    
    for obj_type in args.object_models:
        if obj_type == 'sphere':
            # 固定大小的球体，不生成多个缩放版本
            scale = 1.0  # 固定使用默认缩放
            radius = torch.ones([args.batch_size], dtype=torch.float32, device=device) * scale * 0.05
            obj = SphereModel(obj_type, radius, args.batch_size, device=device)  # 使用物体名称
            objects.append(obj)
            object_names.append(obj_type)  # 仅使用物体名称
        else:
            # 对于其他物体类型，使用固定大小，不生成多个缩放版本
            scale = 1.0  # 固定使用默认缩放
            obj = get_object_model(obj_type, args.batch_size, scale=scale, device=device)
            objects.append(obj)
            object_names.append(obj_type)  # 仅使用物体名称
    
    return objects, object_names


def get_object_names(args):
    """获取物体名称列表，无需创建物体模型"""
    object_names = []
    for obj_type in args.object_models:
        object_names.append(obj_type)
    return object_names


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


def optimize_grasps_batch(args, hand_model, physics_guide, object_model, object_name, target_count):
    """为单个物体批量优化抓取，生成固定数量的成功抓取"""
    
    # 能量计算函数
    def sum_energy(new_fc_error, new_sf_dist, new_pntr, new_hprior):
        new_energy = 0
        new_energy = new_energy + new_fc_error * args.fc_error_weight
        new_energy = new_energy + new_sf_dist * args.sf_dist_weight
        new_energy = new_energy + new_pntr * args.pen_weight
        new_energy = new_energy + new_hprior * args.hprior_weight
        return new_energy
    
    # 初始化接触点池
    contact_group = contact_groups[args.contact_group]
    contact_pools = [torch.tensor(get_contact_pool(g), dtype=torch.long, device=args.device) for g in contact_group][:1]

    # 添加调试信息和错误检查
    if len(contact_pools) == 0:
        raise ValueError(f"接触池为空! contact_group: {contact_group}, contact_groups[{args.contact_group}]: {contact_groups[args.contact_group]}")

    for i, pool in enumerate(contact_pools):
        if len(pool) == 0:
            raise ValueError(f"接触池 {i} 为空! 请检查 get_contact_pool 函数")

    # 收集所有成功的抓取
    all_successful_grasps = []
    
    # 继续生成直到达到目标数量
    max_attempts = target_count * 10  # 最大尝试次数
    current_attempt = 0
    
    pbar = tqdm(total=target_count, desc=f"生成抓取({object_name})", unit="个")
    
    while len(all_successful_grasps) < target_count and current_attempt < max_attempts:
        current_attempt += 1
        
        # 初始化手部姿态
        q = hand_model.random_handcode(args.batch_size, table_top=True)
        
        # 初始化接触点索引
        cpi = []
        for i_contact_set, contact_pool in enumerate(contact_pools):
            if len(contact_pool) == 0:
                raise ValueError(f"接触池 {i_contact_set} 为空，无法生成接触点")
            _contact_pool = contact_pool.unsqueeze(0).tile([args.batch_size, 1])
            cpi_i = torch.randint(0, len(contact_pool), [args.batch_size, args.n_contact], device=args.device, dtype=torch.long)
            contacts = torch.gather(_contact_pool, 1, cpi_i)
            cpi.append(contacts)

        # 修复torch.stack的维度问题
        if len(cpi) == 1:
            # 如果只有一个接触池，直接使用unsqueeze添加维度
            cpi = cpi[0].unsqueeze(1)  # [batch_size, n_contact] -> [batch_size, 1, n_contact]
        else:
            # 如果有多个接触池，使用stack
            cpi = torch.stack(cpi, dim=1)  # [batch_size, n_objects, n_contact]
        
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
        
        # 初始化能量和梯度
        fc_error, sf_dist, pntr, hprior, norm_ali = physics_guide.compute_energy(cpi, cpw, q)
        energy_grad = sum_energy(fc_error, sf_dist, pntr, hprior)
        energy = sum_energy(fc_error, sf_dist, pntr, hprior)
        
        grad_q, grad_w = torch.autograd.grad(energy_grad.sum(), [q, cpw], allow_unused=True)
        
        # 主优化循环 - 按照simple_gaiahand_optimizer.py的方式
        for step in range(args.max_physics):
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
        
        torch.cuda.empty_cache()
        
        # 精细化阶段 - 按照simple_gaiahand_optimizer.py的方式
        args.sf_dist_weight = 20.0
        q = torch.tensor(q.detach().clone(), requires_grad=True)
        cpw = torch.tensor(cpw.detach().clone(), requires_grad=True)
        optimizer = torch.optim.Adam([{"params": q, "lr": 1e-2}, {"params": cpw, "lr": 1e-1}])
        
        for step in range(args.max_refine):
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
        
        # 添加成功的抓取到列表
        for idx in success_indices:
            if len(all_successful_grasps) >= target_count:
                break
                
            # 获取原始的手部位姿
            q_original = q[idx].detach().cpu()
            
            # 获取物体位姿
            object_pos = object_ps[idx, 0].detach().cpu()  # 物体位置
            object_rot = object_rs[idx].detach().cpu()     # 物体旋转矩阵
            
            # 将手部位姿转换为相对于物体的位姿
            q_relative = convert_to_relative_pose(q_original, object_pos, object_rot)
            
            # 保存相对位姿的抓取数据
            all_successful_grasps.append((q_relative, object_name, args.hand_model))
        
        # 更新进度条
        current_count = len(all_successful_grasps)
        pbar.update(current_count - pbar.n)
        
        # 计算成功率
        success_rate = len(success_indices)/args.batch_size*100
        
        # 如果成功率过低且已经尝试了一定次数，跳过该物体
        if success_rate < 10.0:
            print(f"\n跳过物体 {object_name}: 成功率 {success_rate:.1f}% 过低")
            break
            
        pbar.set_postfix({
            '本批次成功': len(success_indices),
            '累计': current_count,
            '目标': target_count,
            '成功率': f'{success_rate:.1f}%'
        })
        
        # 如果达到目标数量，退出循环
        if len(all_successful_grasps) >= target_count:
            break
    
    pbar.close()
    
    # 确保返回的抓取数量不超过目标数量
    return all_successful_grasps[:target_count]


def generate_dro_dataset(args):
    """生成DRO数据集的主函数"""
    # 检查GPU配置
    gpu_count, available_gpu_ids = get_available_gpus()
    
    # 确定要使用的GPU
    if args.single_gpu or gpu_count <= 1:
        # 单GPU模式
        print("使用单GPU模式")
        use_multi_gpu = False
        args.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    else:
        # 多GPU模式
        if args.gpu_ids is not None:
            # 使用指定的GPU ID
            gpu_ids = [gid for gid in args.gpu_ids if gid < gpu_count]
            if not gpu_ids:
                print("指定的GPU ID无效，使用所有可用GPU")
                gpu_ids = available_gpu_ids
        elif args.use_all_gpus:
            # 使用所有可用GPU
            gpu_ids = available_gpu_ids
        else:
            # 默认使用所有可用GPU
            gpu_ids = available_gpu_ids
        
        use_multi_gpu = len(gpu_ids) > 1
        print(f"使用多GPU模式: {gpu_ids}")
    
    # 生成多样化物体
    object_names = get_object_names(args)
    
    # 设置输出路径
    if args.resume:
        resume_path = find_resume_directory(args)
        if resume_path is None:
            print("无法找到可继续的目录，将开始新的生成过程")
            args.resume = False
        else:
            output_path = resume_path
            print(f"继续模式：使用目录 {output_path}")
    
    if not args.resume:
        current_date = datetime.now().strftime("%Y%m%d")
        current_time = datetime.now().strftime("%H%M%S")
        date_folder = os.path.join(args.output_dir, current_date)
        output_path = os.path.join(date_folder, f"{args.dataset_name}_{current_time}")
        os.makedirs(output_path, exist_ok=True)
        print(f"新的生成过程：创建目录 {output_path}")
    
    # 加载已有结果（如果是继续模式）
    existing_results = {}
    completed_objects = set()
    if args.resume:
        existing_results, completed_objects, progress_info = load_existing_results(output_path)
        print(f"已完成的物体: {completed_objects}")
    
    # 过滤掉已完成的物体
    remaining_objects = [obj for obj in object_names if obj not in completed_objects]
    
    if not remaining_objects:
        print("所有物体都已完成！")
        final_dataset_file = merge_all_results(output_path, object_names, args)
        return final_dataset_file
    
    print(f"需要处理的物体: {remaining_objects}")
    
    if use_multi_gpu:
        # 多GPU并行处理
        print(f"使用多GPU并行处理，GPU数量: {len(gpu_ids)}")
        
        # 将物体分配到不同的GPU
        gpu_object_assignments = []
        
        # 智能分配策略：当物体数量少于GPU数量时，只使用需要的GPU数量
        if len(remaining_objects) <= len(gpu_ids):
            # 每个物体分配一个GPU
            for i, obj_name in enumerate(remaining_objects):
                gpu_id = gpu_ids[i]
                gpu_object_assignments.append((gpu_id, [obj_name]))
                print(f"GPU {gpu_id}: 分配物体 {[obj_name]}")
        else:
            # 物体数量多于GPU数量时，平均分配
            objects_per_gpu = len(remaining_objects) // len(gpu_ids)
            remainder = len(remaining_objects) % len(gpu_ids)
            
            start_idx = 0
            for i, gpu_id in enumerate(gpu_ids):
                # 前remainder个GPU多分配一个物体
                current_count = objects_per_gpu + (1 if i < remainder else 0)
                end_idx = start_idx + current_count
                
                assigned_objects = remaining_objects[start_idx:end_idx]
                gpu_object_assignments.append((gpu_id, assigned_objects))
                print(f"GPU {gpu_id}: 分配物体 {assigned_objects}")
                
                start_idx = end_idx
        
        # 启动多进程
        print("启动多进程处理...")
        
        # 设置多进程启动方法
        try:
            mp.set_start_method('spawn', force=True)
        except RuntimeError:
            pass  # 如果已经设置过就跳过
        
        processes = []
        result_queue = Queue()
        
        for gpu_id, assigned_objects in gpu_object_assignments:
            if assigned_objects:  # 只有当有物体分配时才启动进程
                process = Process(
                    target=process_objects_on_gpu,
                    args=(gpu_id, assigned_objects, args, result_queue, output_path)
                )
                process.start()
                processes.append(process)
        
        # 收集结果
        all_results = {}
        for _ in processes:
            gpu_id, processed_object_names = result_queue.get()
            all_results[gpu_id] = processed_object_names
            print(f"收到来自GPU {gpu_id}的结果: {processed_object_names}")
        
        # 等待所有进程完成
        for process in processes:
            process.join()
        
        # 合并所有结果
        final_completed_objects = set()
        for gpu_id, processed_object_names in all_results.items():
            for obj_name in processed_object_names:
                final_completed_objects.add(obj_name)
        
        # 更新completed_objects
        completed_objects.update(final_completed_objects)
        
        print(f"多GPU处理完成！处理了 {len(final_completed_objects)} 个物体")
        
    else:
        # 单GPU处理（原有逻辑）
        print("使用单GPU处理")
        
        # 设置设备
        args.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
        
        # 初始化手部模型
        hand_model = get_hand_model(args.hand_model, args.batch_size, device=args.device)
        physics_guide = PhysicsGuide(hand_model, args)
        
        # 处理每个剩余的物体
        pbar_objects = tqdm(remaining_objects, 
                           desc="处理物体", 
                           total=len(remaining_objects))
        
        for object_name in pbar_objects:
            pbar_objects.set_description(f"处理物体: {object_name}")
            
            # 创建物体模型
            if object_name == 'sphere':
                radius = torch.ones([args.batch_size], dtype=torch.float32, device=args.device) * 0.05
                object_model = SphereModel(object_name, radius, args.batch_size, device=args.device)
            else:
                object_model = get_object_model(object_name, args.batch_size, scale=1.0, device=args.device)
            
            # 更新物理引导器中的物体
            physics_guide.object_models = []
            physics_guide.is_sphere = []
            physics_guide.append_object(object_model)
            
            try:
                # 生成固定数量的抓取
                successful_grasps = optimize_grasps_batch(
                    args, hand_model, physics_guide, object_model, object_name, args.grasps_per_object
                )
                
                # 保存该物体的结果
                save_object_result(output_path, object_name, successful_grasps, args)
                completed_objects.add(object_name)
                
                print(f"物体 {object_name} 完成: {len(successful_grasps)} 个抓取")
                
            except Exception as e:
                print(f"生成物体 {object_name} 时出错: {e}")
                continue
            
            # 更新进度条
            pbar_objects.set_postfix({
                '已完成': len(completed_objects),
                '总计': len(object_names),
                '本物体抓取数': len(successful_grasps) if 'successful_grasps' in locals() else 0
            })
        
        pbar_objects.close()
    
    # 更新和保存进度信息
    save_progress(output_path, completed_objects, len(object_names), args)
    
    print(f"所有物体处理完成! 已完成: {len(completed_objects)}/{len(object_names)}")
    
    # 合并所有结果
    print("开始合并所有结果...")
    final_dataset_file = merge_all_results(output_path, object_names, args)
    
    # 保存最终统计信息
    stats_file = os.path.join(output_path, "dataset_stats.txt")
    with open(stats_file, 'w') as f:
        f.write(f"DRO-Grasp预训练数据集统计\n")
        f.write(f"=" * 40 + "\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"手部模型: {args.hand_model}\n")
        f.write(f"物体类型: {args.object_models}\n")
        f.write(f"每个物体抓取数: {args.grasps_per_object}\n")
        f.write(f"总物体数: {len(object_names)}\n")
        f.write(f"已完成物体数: {len(completed_objects)}\n")
        f.write(f"批处理大小: {args.batch_size}\n")
        f.write(f"GPU使用情况: {'多GPU' if use_multi_gpu else '单GPU'}\n")
        if use_multi_gpu:
            f.write(f"使用的GPU: {gpu_ids}\n")
        f.write(f"优化步数: {args.max_physics}\n")
        f.write(f"精细化步数: {args.max_refine}\n")
        f.write(f"是否继续模式: {'是' if args.resume else '否'}\n")
        f.write(f"\n数据格式说明:\n")
        f.write(f"- 手部位姿已转换为相对于物体的位姿\n")
        f.write(f"- 可视化时物体可放置在原点(0,0,0)，手部位姿相对正确\n")
        f.write(f"- 数据格式: (q_relative, object_name, hand_model)\n")
        f.write(f"- q_relative[:3]: 手部相对于物体的位置\n")
        f.write(f"- q_relative[3:9]: 手部相对于物体的旋转(6D)\n")
        f.write(f"- q_relative[9:]: 手部关节角度\n")
        f.write(f"\n各物体抓取数量:\n")
        for obj_name in object_names:
            if obj_name in completed_objects:
                f.write(f"  {obj_name}: {args.grasps_per_object}\n")
            else:
                f.write(f"  {obj_name}: 0 (未完成)\n")
    
    print(f"统计信息已保存到: {stats_file}")
    print(f"保存路径结构: {output_path}")
    
    return final_dataset_file


if __name__ == "__main__":
    args = parse_args()
    
    # 显示运行信息
    print("=" * 50)
    print("DRO数据集生成器")
    print("=" * 50)
    
    if args.test:
        print("模式: 测试数据集")
    elif args.full:
        print("模式: 完整数据集")
    else:
        print("模式: 自定义配置")
    
    print(f"数据源: {getattr(args, 'data_source', 'default')}")
    print(f"每个物体抓取数: {args.grasps_per_object}")
    print(f"总物体数: {len(args.object_models)}")
    print(f"预计总抓取数: {args.grasps_per_object * len(args.object_models)}")
    print(f"批处理大小: {args.batch_size}")
    print(f"手部模型: {args.hand_model}")
    print(f"物体类型: {args.object_models}")
    
    # 显示GPU使用情况
    gpu_count, available_gpu_ids = get_available_gpus()
    if args.single_gpu:
        print("GPU模式: 单GPU模式（强制）")
    elif args.use_all_gpus or (gpu_count > 1 and not args.single_gpu):
        if args.gpu_ids is not None:
            print(f"GPU模式: 多GPU模式（指定GPU: {args.gpu_ids}）")
        else:
            print(f"GPU模式: 多GPU模式（使用所有可用GPU: {available_gpu_ids}）")
    else:
        print("GPU模式: 单GPU模式")
    
    if args.resume:
        print("继续模式: 是")
        if args.resume_dir:
            print(f"指定继续目录: {args.resume_dir}")
        else:
            print("自动查找最新目录")
    else:
        print("继续模式: 否")
    
    print("=" * 50)
    
    dataset_file = generate_dro_dataset(args)
    print("=" * 50)
    print("数据集生成完成!")
    print(f"最终数据集文件: {dataset_file}")
    print("=" * 50) 

# 多GPU使用示例:
# 
# 1. 使用所有可用GPU:
#    python generate_dro_dataset.py --test --use_all_gpus
# 
# 2. 使用指定的GPU:
#    python generate_dro_dataset.py --test --gpu_ids 0 1 2
# 
# 3. 强制使用单GPU:
#    python generate_dro_dataset.py --test --single_gpu
# 
# 4. 完整数据集使用多GPU:
#    python generate_dro_dataset.py --full --use_all_gpus
# 
# 5. 从断点继续，使用多GPU:
#    python generate_dro_dataset.py --test --resume --use_all_gpus
# 
# 注意：多GPU模式使用多进程，每个GPU处理一部分物体。
# 确保有足够的GPU内存来支持batch_size的处理。 