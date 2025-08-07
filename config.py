#!/usr/bin/env python3
"""
DRO数据集生成配置文件

包含测试和完整数据集生成的所有参数配置
"""

import os
import json


def load_split_train_objects():
    """
    从split文件中加载train数据
    
    Returns:
        list: 训练物体列表，格式为 ['contactdb/alarm_clock', 'ycb/bleach_cleanser', ...]
    """
    split_file_path = "/home/woltim233/dro/data/CMapDataset_filtered/split_train_validate_objects.json"
    
    if not os.path.exists(split_file_path):
        print(f"警告: split文件不存在: {split_file_path}")
        return []
    
    try:
        with open(split_file_path, 'r') as f:
            split_data = json.load(f)
        
        train_objects = split_data.get('train', [])
        
        # 将格式从"contactdb+xxx"转换为"contactdb/xxx"
        converted_objects = []
        for obj in train_objects:
            if '+' in obj:
                dataset_name, obj_name = obj.split('+', 1)
                converted_objects.append(f"{dataset_name}/{obj_name}")
            else:
                converted_objects.append(obj)
        
        print(f"从split文件加载了 {len(converted_objects)} 个训练物体")
        return converted_objects
        
    except Exception as e:
        print(f"加载split文件时出错: {e}")
        return []


def load_split_validate_objects():
    """
    从split文件中加载validate数据
    
    Returns:
        list: 验证物体列表，格式为 ['contactdb/apple', 'ycb/baseball', ...]
    """
    split_file_path = "/home/woltim233/dro/data/CMapDataset_filtered/split_train_validate_objects.json"
    
    if not os.path.exists(split_file_path):
        print(f"警告: split文件不存在: {split_file_path}")
        return []
    
    try:
        with open(split_file_path, 'r') as f:
            split_data = json.load(f)
        
        validate_objects = split_data.get('validate', [])
        
        # 将格式从"contactdb+xxx"转换为"contactdb/xxx"
        converted_objects = []
        for obj in validate_objects:
            if '+' in obj:
                dataset_name, obj_name = obj.split('+', 1)
                converted_objects.append(f"{dataset_name}/{obj_name}")
            else:
                converted_objects.append(obj)
        
        print(f"从split文件加载了 {len(converted_objects)} 个验证物体")
        return converted_objects
        
    except Exception as e:
        print(f"加载split文件时出错: {e}")
        return []


def get_available_objects(source='all'):
    """
    获取可用的对象列表，支持DRO项目和multigrasp项目的物体
    DRO路径: /home/woltim233/dro/data/data_urdf/object
    multigrasp路径: /home/woltim233/multigrasp/data/objects
    
    Args:
        source (str): 数据源选择，可选值：
            - 'all': 使用所有可用物体 (默认)
            - 'multigrasp': 只使用multigrasp物体
            - 'dro': 只使用DRO物体 (contactdb + ycb)
            - 'contactdb': 只使用ContactDB物体
            - 'ycb': 只使用YCB物体
    """
    dro_object_path = "/home/woltim233/dro/data/data_urdf/object"
    multigrasp_object_path = "/home/woltim233/multigrasp/data/objects"
    available_objects = []
    
    # 检查multigrasp物体
    if source in ['all', 'multigrasp'] and os.path.exists(multigrasp_object_path):
        multigrasp_objects = []
        for obj_name in os.listdir(multigrasp_object_path):
            obj_dir = os.path.join(multigrasp_object_path, obj_name)
            if os.path.isdir(obj_dir):
                # 检查必要文件是否存在
                stl_file = os.path.join(obj_dir, f"{obj_name}.stl")
                urdf_file = os.path.join(obj_dir, f"{obj_name}.urdf") 
                sdfield_file = os.path.join(obj_dir, "sdfield.pt")
                
                if all(os.path.exists(f) for f in [stl_file, urdf_file, sdfield_file]):
                    # multigrasp物体不需要前缀，因为ObjectModels.py会在names.json中查找
                    multigrasp_objects.append(obj_name)
        
        available_objects.extend(sorted(multigrasp_objects))
        print(f"找到 {len(multigrasp_objects)} 个multigrasp物体")
    
    # 检查ContactDB物体
    if source in ['all', 'dro', 'contactdb'] and os.path.exists(dro_object_path):
        contactdb_path = os.path.join(dro_object_path, "contactdb")
        if os.path.exists(contactdb_path):
            contactdb_objects = []
            for obj_name in os.listdir(contactdb_path):
                obj_dir = os.path.join(contactdb_path, obj_name)
                if os.path.isdir(obj_dir):
                    # 检查必要文件是否存在
                    stl_file = os.path.join(obj_dir, f"{obj_name}.stl")
                    urdf_file = os.path.join(obj_dir, f"{obj_name}.urdf") 
                    sdfield_file = os.path.join(obj_dir, "sdfield.pt")
                    
                    if all(os.path.exists(f) for f in [stl_file, urdf_file, sdfield_file]):
                        # DRO物体需要前缀以区分数据源
                        contactdb_objects.append(f"contactdb/{obj_name}")
            
            available_objects.extend(sorted(contactdb_objects))
            print(f"找到 {len(contactdb_objects)} 个ContactDB物体")
    
    # 检查YCB物体
    if source in ['all', 'dro', 'ycb'] and os.path.exists(dro_object_path):
        ycb_path = os.path.join(dro_object_path, "ycb")
        if os.path.exists(ycb_path):
            ycb_objects = []
            for obj_name in os.listdir(ycb_path):
                obj_dir = os.path.join(ycb_path, obj_name)
                if os.path.isdir(obj_dir):
                    # 检查必要文件是否存在
                    stl_file = os.path.join(obj_dir, f"{obj_name}.stl")
                    urdf_file = os.path.join(obj_dir, f"{obj_name}.urdf")
                    sdfield_file = os.path.join(obj_dir, "sdfield.pt")
                    
                    if all(os.path.exists(f) for f in [stl_file, urdf_file, sdfield_file]):
                        # DRO物体需要前缀以区分数据源
                        ycb_objects.append(f"ycb/{obj_name}")
            
            available_objects.extend(sorted(ycb_objects))
            print(f"找到 {len(ycb_objects)} 个YCB物体")
    
    print(f"总共找到 {len(available_objects)} 个可用物体 (数据源: {source})")
    return available_objects


# 获取可用的对象模型 - 默认使用所有可用物体
AVAILABLE_OBJECTS = get_available_objects('all')

# 不同数据源的物体列表
MULTIGRASP_OBJECTS = get_available_objects('multigrasp')

# DRO物体列表 - 只使用split文件中的train数据
DRO_OBJECTS = [
    "contactdb/alarm_clock", "contactdb/banana", "contactdb/binoculars",
    "contactdb/cell_phone", "contactdb/cube_large", "contactdb/cube_medium",
    "contactdb/cube_small", "contactdb/cylinder_large", "contactdb/cylinder_small",
    "contactdb/elephant", "contactdb/flashlight", "contactdb/hammer",
    "contactdb/light_bulb", "contactdb/mouse", "contactdb/piggy_bank", "contactdb/ps_controller",
    "contactdb/pyramid_large", "contactdb/pyramid_medium", "contactdb/pyramid_small",
    "contactdb/stanford_bunny", "contactdb/stapler", "contactdb/toothpaste", "contactdb/torus_large",
    "contactdb/torus_medium", "contactdb/torus_small", "contactdb/train",
    "ycb/bleach_cleanser", "ycb/cracker_box", "ycb/foam_brick", "ycb/gelatin_box", "ycb/hammer",
    "ycb/lemon", "ycb/master_chef_can", "ycb/mini_soccer_ball", "ycb/mustard_bottle", "ycb/orange", "ycb/peach",
    "ycb/pitcher_base", "ycb/plum", "ycb/power_drill", "ycb/pudding_box",
    "ycb/rubiks_cube", "ycb/sponge", "ycb/strawberry", "ycb/sugar_box", "ycb/toy_airplane",
    "ycb/tuna_fish_can", "ycb/wood_block"
]

CONTACTDB_OBJECTS = get_available_objects('contactdb')
YCB_OBJECTS = get_available_objects('ycb')

# 测试数据集配置 - 可以选择不同的数据源
TEST_CONFIG = {
    'batch_size': 100,
    'max_physics': 4000,
    'max_refine': 1000,
    'total_grasps': 20,
    'hand_model': 'gaiahand',
    'object_models': MULTIGRASP_OBJECTS,  # 默认使用multigrasp物体
    
    'object_scale_range': [1.0, 1.0],  # 取消大小随机化，固定为1.0
    'output_dir': 'test_dro_dataset',
    'dataset_name': 'gaiahand_test',
    'dro_object_path': '/home/woltim233/dro/data/data_urdf/object',  # 添加DRO物体路径
    'multigrasp_object_path': '/home/woltim233/multigrasp/data/objects',  # 添加multigrasp物体路径
    'data_source': 'multigrasp',  # 数据源标识
    'n_contact': 4,
    'contact_group': 0,
    'starting_temperature': 8.0,
    'contact_switch': 0.25,
    'temperature_decay': 0.95,
    'stepsize_period': 100,
    'annealing_period': 50,
    'langevin_probability': 0.85,
    'noise_size': 0.01,
    'fc_error_weight': 1.0,
    'hprior_weight': 10.0,
    'pen_weight': 10.0,
    'sf_dist_weight': 10.0,
    'success_fc_threshold': 0.5,
    'success_pen_threshold': 0.02,
    'success_sf_threshold': 0.02,
    'levitate': False
}

# 完整数据集配置 - 可以选择不同的数据源
FULL_CONFIG = {
    'batch_size': 1048,
    'max_physics': 4000,
    'max_refine': 1000,
    'total_grasps': 500000,
    'hand_model': 'gaiahand',
    'object_models': MULTIGRASP_OBJECTS,  # 默认使用multigrasp物体
    'object_scale_range': [1.0, 1.0],  # 取消大小随机化，固定为1.0
    'output_dir': 'dro_dataset',
    'dataset_name': 'gaiahand_full',
    'dro_object_path': '/home/woltim233/dro/data/data_urdf/object',  # 添加DRO物体路径
    'multigrasp_object_path': '/home/woltim233/multigrasp/data/objects',  # 添加multigrasp物体路径
    'data_source': 'multigrasp',  # 数据源标识
    'n_contact': 4,
    'contact_group': 0,
    'starting_temperature': 8.0,
    'contact_switch': 0.25,
    'temperature_decay': 0.95,
    'stepsize_period': 100,
    'annealing_period': 50,
    'langevin_probability': 0.85, 
    'noise_size': 0.01,
    'fc_error_weight': 1.0,
    'hprior_weight': 10.0,
    'pen_weight': 10.0,
    'sf_dist_weight': 10.0,
    'success_fc_threshold': 0.5,
    'success_pen_threshold': 0.02,
    'success_sf_threshold': 0.02,
    'levitate': False
}


def get_test_config(data_source='multigrasp'):
    """
    获取测试配置
    
    Args:
        data_source (str): 数据源选择，可选值：
            - 'multigrasp': 只使用multigrasp物体 (默认)
            - 'dro': 使用DRO物体 (contactdb + ycb，已限制为split中的train数据)
            - 'contactdb': 只使用ContactDB物体
            - 'ycb': 只使用YCB物体
            - 'all': 使用所有可用物体
    """
    config = TEST_CONFIG.copy()
    
    # 根据数据源选择物体列表
    if data_source == 'multigrasp':
        config['object_models'] = MULTIGRASP_OBJECTS
        config['object_models'] = ['bottle','cube']
        config['dataset_name'] = 'gaiahand_test_multigrasp'
    elif data_source == 'dro':
        config['object_models'] = DRO_OBJECTS
        config['object_models'] = ['contactdb/apple','ycb/pear']
        config['dataset_name'] = 'gaiahand_test_dro'
    elif data_source == 'contactdb':
        config['object_models'] = CONTACTDB_OBJECTS
        config['dataset_name'] = 'gaiahand_test_contactdb'
    elif data_source == 'ycb':
        config['object_models'] = YCB_OBJECTS
        config['dataset_name'] = 'gaiahand_test_ycb'
    elif data_source == 'all':
        config['object_models'] = AVAILABLE_OBJECTS
        config['dataset_name'] = 'gaiahand_test_all'
    else:
        raise ValueError(f"不支持的数据源: {data_source}")
    
    config['data_source'] = data_source
    print(f"测试配置 - 数据源: {data_source}")
    print(f"使用物体数量: {len(config['object_models'])}")
    print(f"数据集名称: {config['dataset_name']}")
    return config


def get_full_config(data_source='multigrasp'):
    """
    获取完整配置
    
    Args:
        data_source (str): 数据源选择，可选值：
            - 'multigrasp': 只使用multigrasp物体 (默认)
            - 'dro': 使用DRO物体 (contactdb + ycb，已限制为split中的train数据)
            - 'contactdb': 只使用ContactDB物体
            - 'ycb': 只使用YCB物体
            - 'all': 使用所有可用物体
    """
    config = FULL_CONFIG.copy()
    
    # 根据数据源选择物体列表
    if data_source == 'multigrasp':
        config['object_models'] = MULTIGRASP_OBJECTS
        config['dataset_name'] = 'gaiahand_full_multigrasp'
    elif data_source == 'dro':
        config['object_models'] = DRO_OBJECTS
        config['dataset_name'] = 'gaiahand_full_dro'
    elif data_source == 'contactdb':
        config['object_models'] = CONTACTDB_OBJECTS
        config['dataset_name'] = 'gaiahand_full_contactdb'
    elif data_source == 'ycb':
        config['object_models'] = YCB_OBJECTS
        config['dataset_name'] = 'gaiahand_full_ycb'
    elif data_source == 'all':
        config['object_models'] = AVAILABLE_OBJECTS
        config['dataset_name'] = 'gaiahand_full_all'
    else:
        raise ValueError(f"不支持的数据源: {data_source}")
    
    config['data_source'] = data_source
    print(f"完整配置 - 数据源: {data_source}")
    print(f"使用物体数量: {len(config['object_models'])}")
    print(f"数据集名称: {config['dataset_name']}")
    return config


def create_args_from_config(config_dict):
    """从配置字典创建argparse.Namespace对象"""
    import argparse
    return argparse.Namespace(**config_dict)


def print_available_objects():
    """打印所有可用的物体"""
    print("可用物体列表:")
    print(f"DRO路径: /home/woltim233/dro/data/data_urdf/object")
    print(f"multigrasp路径: /home/woltim233/multigrasp/data/objects")
    print("-" * 50)
    
    print(f"数据源统计:")
    print(f"  multigrasp物体: {len(MULTIGRASP_OBJECTS)} 个")
    print(f"  DRO物体 (仅split中的train数据): {len(DRO_OBJECTS)} 个")
    print(f"  ContactDB物体: {len(CONTACTDB_OBJECTS)} 个")
    print(f"  YCB物体: {len(YCB_OBJECTS)} 个")
    print(f"  所有物体: {len(AVAILABLE_OBJECTS)} 个")
    print("-" * 50)
    
    print(f"multigrasp物体 ({len(MULTIGRASP_OBJECTS)}个):")
    for i, obj in enumerate(MULTIGRASP_OBJECTS, 1):
        # multigrasp物体名称没有前缀
        print(f"  {i:2d}. {obj}")
    
    print(f"\nDRO物体 - split train数据 ({len(DRO_OBJECTS)}个):")
    for i, obj in enumerate(DRO_OBJECTS, 1):
        obj_name = obj.split("/")[1] if "/" in obj else obj  # 去掉前缀显示
        dataset_name = obj.split("/")[0] if "/" in obj else "unknown"
        print(f"  {i:2d}. {obj_name} ({dataset_name})")
    
    print(f"\n物体文件结构:")
    print("- {name}.stl: 3D几何模型")
    print("- {name}.urdf: 物理描述文件")
    print("- sdfield.pt: 预训练的场函数模型")
    print("- coacd_allinone.obj: 碰撞检测模型 (DRO物体)")
    print("- coacd_decomposed_object_one_link.urdf: 分解后的URDF文件 (DRO物体)")
    print("\n支持的数据源:")
    print("✓ multigrasp: 只使用multigrasp物体")
    print("✓ dro: 使用DRO物体 (已限制为split文件中的train数据)")
    print("✓ contactdb: 只使用ContactDB物体")
    print("✓ ycb: 只使用YCB物体")
    print("✓ all: 使用所有可用物体")
    print("\n使用方法:")
    print("  get_test_config('multigrasp')      # 测试配置，只用multigrasp物体")
    print("  get_full_config('dro')             # 完整配置，使用DRO物体(split train)")
    print("  get_test_config('all')             # 测试配置，使用所有物体")
    print("\n注意事项:")
    print("- multigrasp物体名称格式: bottle, cube, sphere 等")
    print("- DRO物体名称格式: contactdb/apple, ycb/banana 等")
    print("- DRO物体已限制为split_train_validate_objects.json中的train数据")


if __name__ == "__main__":
    print("DRO数据集配置信息:")
    print("=" * 50)
    print_available_objects()
    
    print("\n" + "=" * 50)
    print("配置示例:")
    print("=" * 50)
    
    print("\n1. multigrasp数据源测试配置:")
    test_config_multigrasp = get_test_config('multigrasp')
    
    print("\n2. DRO数据源测试配置 (使用split train数据):")
    test_config_dro = get_test_config('dro')
    
    print("\n3. DRO数据源完整配置 (使用split train数据):")
    full_config_dro = get_full_config('dro') 