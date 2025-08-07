import numpy as np
import torch
import torch.nn.functional as F

# GaiaHand Link索引映射
# 00: 'right_base_link'
# 01: 'right_index_pro_Link'  
# 02: 'right_index_thi_Link'
# 03: 'right_index_sec_Link'
# 04: 'right_middle_pro_Link'
# 05: 'right_middle_thi_Link'
# 06: 'right_middle_sec_Link'
# 07: 'right_ring_pro_Link'
# 08: 'right_ring_thi_Link'
# 09: 'right_ring_sec_Link'
# 10: 'right_pinky_pro_Link'
# 11: 'right_pinky_thi_Link'
# 12: 'right_pinky_sec_Link'
# 13: 'right_thumb_pro_Link'
# 14: 'right_thumb_thi_Link'
# 15: 'right_thumb_sec_Link'

# GaiaHand Joint索引映射 
# 00: 'right_index_base_pro_joint'
# 01: 'right_index_pro_thi_joint'
# 02: 'right_index_thi_sec_joint'
# 03: 'right_middle_base_pro_joint'
# 04: 'right_middle_pro_thi_joint'
# 05: 'right_middle_thi_sec_joint'
# 06: 'right_ring_base_pro_joint'
# 07: 'right_ring_pro_thi_joint'
# 08: 'right_ring_thi_sec_joint'
# 09: 'right_pinky_base_pro_joint'
# 10: 'right_pinky_pro_thi_joint'
# 11: 'right_pinky_thi_sec_joint'
# 12: 'right_thumb_base_pro_joint'
# 13: 'right_thumb_pro_thi_joint'
# 14: 'right_thumb_thi_sec_joint'


def get_contact_pool(contact):
    """
    根据接触的手指部位返回相应的链接索引池
    contact: 包含接触部位的列表
    0: Palm (base_link)
    1: Thumb  
    2: Index
    3: Middle 
    4: Ring
    5: Pinky
    
    注意：索引对应于contact_gaiahand.json中的实际接触点顺序：
    0: right_base_link
    1: right_index_thi_Link
    2: right_index_sec_Link  
    3: right_middle_thi_Link
    4: right_middle_sec_Link
    5: right_ring_thi_Link
    6: right_ring_sec_Link
    7: right_pinky_thi_Link
    8: right_pinky_sec_Link
    9: right_thumb_thi_Link
    10: right_thumb_sec_Link
    """
    idxs_pool = []
    
    if 0 in contact:  # Palm (base_link)
        idxs_pool += [0]
    if 1 in contact:  # Thumb
        idxs_pool += [9, 10]  # thumb_thi, thumb_sec
    if 2 in contact:  # Index 
        idxs_pool += [1, 2]   # index_thi, index_sec
    if 3 in contact:  # Middle
        idxs_pool += [3, 4]   # middle_thi, middle_sec
    if 4 in contact:  # Ring
        idxs_pool += [5, 6]   # ring_thi, ring_sec
    if 5 in contact:  # Pinky
        idxs_pool += [7, 8]   # pinky_thi, pinky_sec
        
    return idxs_pool


def contact_joint_mask(fingers, contact):
    """
    根据手指和接触情况生成关节掩码
    fingers: 参与运动的手指列表
    contact: 接触的手指部位列表
    """
    idxs_pool = []
    joint_mask = np.zeros(15, dtype=float)  # GaiaHand有15个关节
    
    if 0 in contact:  # Palm - 无对应关节
        pass
        
    if 1 in contact:  # Thumb contact
        idxs_pool += [9, 10]  # thumb_thi, thumb_sec (接触点索引)
    if 1 in fingers:  # Thumb movement
        joint_mask[12:15] = 1.0    # thumb joints
        
    if 2 in contact:  # Index contact  
        idxs_pool += [1, 2]   # index_thi, index_sec (接触点索引)
    if 2 in fingers:  # Index movement
        joint_mask[0:3] = 1.0      # index joints
        
    if 3 in contact:  # Middle contact
        idxs_pool += [3, 4]   # middle_thi, middle_sec (接触点索引)
    if 3 in fingers:  # Middle movement
        joint_mask[3:6] = 1.0      # middle joints
        
    if 4 in contact:  # Ring contact
        idxs_pool += [5, 6]   # ring_thi, ring_sec (接触点索引)
    if 4 in fingers:  # Ring movement  
        joint_mask[6:9] = 1.0      # ring joints
        
    if 5 in contact:  # Pinky contact
        idxs_pool += [7, 8]   # pinky_thi, pinky_sec (接触点索引)
    if 5 in fingers:  # Pinky movement
        joint_mask[9:12] = 1.0     # pinky joints
    
    return idxs_pool, joint_mask


def joint_mask_gaia(contact_idxs, fix_knuckle=True):
    """
    为GaiaHand生成关节掩码用于约束优化
    contact_idxs: (B, N_c) 接触点索引张量
    fix_knuckle: 是否固定基础关节
    """
    B, N_c = contact_idxs.shape
    joint_mask = torch.ones(B, 15, dtype=torch.float32, device=contact_idxs.device)
    
    # GaiaHand的接触点到关节映射
    # 接触点索引对应于contact_gaiahand.json中的顺序
    cid_to_finger = [
        [],                    # 0: right_base_link - 无关节
        [0, 1, 2],            # 1: right_index_thi_Link -> index joints [0,1,2] 
        [0, 1, 2],            # 2: right_index_sec_Link -> index joints [0,1,2]
        [3, 4, 5],            # 3: right_middle_thi_Link -> middle joints [3,4,5]
        [3, 4, 5],            # 4: right_middle_sec_Link -> middle joints [3,4,5] 
        [6, 7, 8],            # 5: right_ring_thi_Link -> ring joints [6,7,8]
        [6, 7, 8],            # 6: right_ring_sec_Link -> ring joints [6,7,8]
        [9, 10, 11],          # 7: right_pinky_thi_Link -> pinky joints [9,10,11]
        [9, 10, 11],          # 8: right_pinky_sec_Link -> pinky joints [9,10,11]
        [12, 13, 14],         # 9: right_thumb_thi_Link -> thumb joints [12,13,14]
        [12, 13, 14]          # 10: right_thumb_sec_Link -> thumb joints [12,13,14]
    ]   
    
    for cid, jid in enumerate(cid_to_finger):
        if len(jid) == 0:
            continue
        to_fix = torch.zeros(B, dtype=torch.bool, device=contact_idxs.device)
        for i_c in range(N_c):
            to_fix = to_fix | (contact_idxs[:, i_c] == cid)
        for j in jid:
            joint_mask[torch.where(to_fix)[0], j] = 0.0
        
    return joint_mask


# GaiaHand接触组合定义
contact_groups = [
    # 所有手指组合
    [ [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5] ],
    # 两个手指组合  
    [ [0, 1, 2, 3], [0, 3, 4, 5] ],
    [ [0, 1, 2], [0, 2, 3, 4, 5] ],
    [ [0, 1, 5], [0, 2, 3, 4] ],
]


# GaiaHand手指名称映射
FINGER_NAMES = {
    0: 'palm',
    1: 'thumb', 
    2: 'index',
    3: 'middle',
    4: 'ring', 
    5: 'pinky'
}

# GaiaHand关节名称列表
JOINT_NAMES = [
    'right_index_base_pro_joint',    # 0
    'right_index_pro_thi_joint',     # 1  
    'right_index_thi_sec_joint',     # 2
    'right_middle_base_pro_joint',   # 3
    'right_middle_pro_thi_joint',    # 4
    'right_middle_thi_sec_joint',    # 5
    'right_ring_base_pro_joint',     # 6
    'right_ring_pro_thi_joint',      # 7
    'right_ring_thi_sec_joint',      # 8
    'right_pinky_base_pro_joint',    # 9
    'right_pinky_pro_thi_joint',     # 10
    'right_pinky_thi_sec_joint',     # 11
    'right_thumb_base_pro_joint',    # 12
    'right_thumb_pro_thi_joint',     # 13
    'right_thumb_thi_sec_joint'      # 14
]

# GaiaHand链接名称列表  
LINK_NAMES = [
    'right_base_link',        # 0
    'right_index_pro_Link',   # 1
    'right_index_thi_Link',   # 2
    'right_index_sec_Link',   # 3
    'right_middle_pro_Link',  # 4
    'right_middle_thi_Link',  # 5
    'right_middle_sec_Link',  # 6
    'right_ring_pro_Link',    # 7
    'right_ring_thi_Link',    # 8
    'right_ring_sec_Link',    # 9
    'right_pinky_pro_Link',   # 10
    'right_pinky_thi_Link',   # 11
    'right_pinky_sec_Link',   # 12
    'right_thumb_pro_Link',   # 13
    'right_thumb_thi_Link',   # 14
    'right_thumb_sec_Link'    # 15
] 